"""Train the relation graph network on the output of prepare_3dssg.py and compare it with the baselines.

    python tools/train_relations.py <graphs.pkl> <output dir> [--rounds 3] [--epochs 40] [--seed 0]

--rounds 0 is the same network without message passing. Best epoch and thresholds come from training rooms that are held out;
the official validation rooms are only used for the final numbers.
"""
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relationship_prediction.graph_features import PAIR_FEATURES
from relationship_prediction.graph_net import RelationGraphNet

# left/right/front/behind depend on the viewer, comparisons (bigger, same color, ...) can be computed
RELATIONS = ["close by", "attached to", "standing on", "lying on", "hanging on", "supported by", "standing in", "build in",
             "leaning against", "connected to", "belonging to", "lying in", "part of", "cover"]
F = {n: i for i, n in enumerate(PAIR_FEATURES)}


def load(path, name_table):
    graphs = pickle.load(open(path, "rb"))
    for g in graphs:
        index = {i: k for k, i in enumerate(g["ids"])}
        row = {tuple(p): k for k, p in enumerate(g["pairs"].tolist())}
        y = np.zeros((len(g["pairs"]), len(RELATIONS)), np.float32)
        missed = np.zeros(len(RELATIONS), int)  # labeled, but too far apart to be asked
        for a, b, r in set(g["relations"]):
            if r in RELATIONS and a in index and b in index and a != b:
                k = row.get((index[a], index[b]))
                if k is None:
                    missed[RELATIONS.index(r)] += 1
                else:
                    y[k, RELATIONS.index(r)] = 1
        g.update(y=y, missed=missed, embeddings=np.array([name_table.get(n, np.zeros(512)) for n in g["names"]], np.float32).reshape(-1, 512))
    return [g for g in graphs if len(g["pairs"])]


class NameNoise:
    """Wrong names as a 2D model gives them: a similar name (bed -> mattress), a vague one (object), rarely any other."""
    VAGUE = ["object", "furniture", "decoration", "item"]

    def __init__(self, table, similar=0.25, vague=0.08, other=0.04, neighbors=8):
        self.names, self.p = table["names"].tolist(), (similar, vague, other)
        self.embeddings = table["embeddings"].astype(np.float32)
        likeness = self.embeddings @ self.embeddings.T
        np.fill_diagonal(likeness, -1)
        self.similar = np.argsort(-likeness, axis=1)[:, :neighbors]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.vague = [self.index[n] for n in self.VAGUE if n in self.index]

    def __call__(self, names, embeddings, rng):
        out, kind = embeddings.copy(), rng.random(len(names))
        similar, vague, other = np.cumsum(self.p)
        for k, n in enumerate(names):
            if kind[k] < similar and n in self.index:
                out[k] = self.embeddings[rng.choice(self.similar[self.index[n]])]
            elif similar <= kind[k] < vague:
                out[k] = self.embeddings[rng.choice(self.vague)]
            elif vague <= kind[k] < other:
                out[k] = self.embeddings[rng.integers(len(self.names))]
        return out


def batch(graphs, device, augment=None, names=True, noise=None):
    points, boxes, features = ([g[k].astype(np.float32) for g in graphs] for k in ("points", "boxes", "pair_features"))
    embeddings = np.concatenate([g["embeddings"] for g in graphs])
    if augment is not None and noise is not None:
        embeddings = noise([n for g in graphs for n in g["names"]], embeddings, augment)
    if augment is not None:  # turn and mirror every room, hide some names
        for k in range(len(graphs)):
            t = augment.random() * 2 * np.pi
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32) @ np.diag([augment.choice([-1, 1]), 1]).astype(np.float32)
            points[k], features[k] = points[k].copy(), features[k].copy()
            points[k][..., :2] = points[k][..., :2] @ R.T
            features[k][:, :2] = features[k][:, :2] @ R.T
        embeddings = embeddings * (augment.random((len(embeddings), 1)) > 0.3)
    if not names:
        embeddings = embeddings * 0
    offset = np.cumsum([0] + [len(g["boxes"]) for g in graphs])
    pairs = np.concatenate([g["pairs"] + o for g, o in zip(graphs, offset)])
    to = lambda x, t=torch.float32: torch.as_tensor(x, dtype=t, device=device)
    return (to(np.concatenate(points)), to(np.concatenate(boxes)), to(embeddings), to(pairs, torch.int64), to(np.concatenate(features))), \
        to(np.concatenate([g["y"] for g in graphs]))


def predict(model, graphs, device, names=True):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(*batch(graphs[k:k + 16], device, names=names)[0]).sigmoid().cpu().numpy() for k in range(0, len(graphs), 16)])


def average_precision(y, scores, missed):
    """Per relation; relations between pairs that were never asked count as not found."""
    found, missed = y.sum(0), np.broadcast_to(missed, y.shape[1])
    return np.array([average_precision_score(y[:, r], scores[:, r]) * found[r] / (found[r] + missed[r]) if found[r] else np.nan for r in range(y.shape[1])])


def best_thresholds(y, scores):
    grid = np.linspace(.05, .95, 19)
    return np.array([grid[np.argmax([f1(y[:, [r]], scores[:, [r]] > t, 0)[0] for t in grid])] for r in range(y.shape[1])])


def f1(y, predicted, missed):
    return 2 * (y * predicted).sum(0) / np.maximum(y.sum(0) + missed + predicted.sum(0), 1)


def rules(g):
    """Relations from the measurements alone. Lying and standing differ only in the shape of the object."""
    f = g["pair_features"]
    out = np.zeros((len(f), len(RELATIONS)), bool)
    set_ = lambda name, mask: out.__setitem__((slice(None), RELATIONS.index(name)), mask)
    contact = f[:, F["gap"]] < 0.05
    size = g["boxes"][g["pairs"][:, 0]]
    flat = size[:, 2] < 0.4 * size[:, :2].max(1)
    on = contact & (f[:, F["contact height source"]] < 0.35) & (f[:, F["dz"]] > 0) & (f[:, F["footprint share source"]] > 0.3) & (f[:, F["bottom - bottom"]] > -0.05)
    set_("standing on", on & ~flat)
    set_("lying on", on & flat)
    set_("attached to", contact & ~on & (size[:, 3] > 0.3) & (f[:, F["footprint ratio"]] < 0))
    set_("close by", f[:, F["gap"]] < 0.3)
    return out


def tuned_rules(train, dev, test):
    """Rules with learned limits: one small decision tree per relation, on the measurements only (no names, no neighbors)."""
    from sklearn.tree import DecisionTreeClassifier
    inputs = lambda graphs: np.concatenate([np.hstack([g["pair_features"][:, 2:], g["boxes"][g["pairs"][:, 0]], g["boxes"][g["pairs"][:, 1]]]) for g in graphs])
    y, x, x_dev, x_test = np.concatenate([g["y"] for g in train]), inputs(train), inputs(dev), inputs(test)
    trees = [DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=0).fit(x, y[:, k] > 0) for k in range(y.shape[1])]
    score = lambda x: np.stack([t.predict_proba(x)[:, 1] if t.n_classes_ > 1 else np.zeros(len(x)) for t in trees], 1)
    return score(x_dev), score(x_test)


def thesis_net(graphs):
    """The relation network of the thesis: exactly one relation per pair, nothing for names it does not know."""
    import os
    os.chdir(Path(__file__).resolve().parents[1])
    from relationship_prediction.relation_net import load_model
    model, name2idx, label2idx, idx2label = load_model("relationship_prediction/relation_model.pth", "cpu")
    out, known = [], 0
    for g in graphs:
        i, j = g["pairs"].T
        ok = np.array([n in name2idx for n in g["names"]])
        ok = ok[i] & ok[j]
        known += ok.sum()
        o = np.zeros((len(i), len(RELATIONS)), bool)
        if ok.any():
            a, ii, jj = g["aabb"], i[ok], j[ok]
            delta = a[ii, :3] - a[jj, :3]
            x = np.column_stack([delta, np.linalg.norm(delta, axis=1), a[ii, 3:], a[jj, 3:]])
            c = torch.tensor([[name2idx[g["names"][p]], name2idx[g["names"][q]]] for p, q in zip(ii, jj)])
            with torch.no_grad():
                best = model(c, torch.tensor(x, dtype=torch.float32)).argmax(1).tolist()
            for k, b in zip(np.flatnonzero(ok), best):
                if idx2label[b] in RELATIONS:
                    o[k, RELATIONS.index(idx2label[b])] = True
        out.append(o)
    return np.concatenate(out), known


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("graphs"); p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=3); p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--name-noise", action="store_true", help="train with some similar, vague and wrong names")
    p.add_argument("--evaluate", action="store_true", help="only score the network that is already in the output dir")
    p.add_argument("--baselines", action="store_true", help="only score the rules and the thesis network")
    a = p.parse_args()
    a.graphs, a.output = Path(a.graphs).resolve(), a.output.resolve()
    table = np.load(Path(__file__).resolve().parents[1] / "label_mapping/name_embeddings.npz")
    graphs = load(a.graphs, dict(zip(table["names"].tolist(), table["embeddings"])))
    rooms = sorted({g["room"] for g in graphs if g["split"] == "train"})
    held_out = set(np.random.default_rng(0).permutation(rooms)[:max(1, len(rooms) // 10)])
    train = [g for g in graphs if g["split"] == "train" and g["room"] not in held_out]
    dev = [g for g in graphs if g["split"] == "train" and g["room"] in held_out]
    test = [g for g in graphs if g["split"] == "validation"]
    assert not {g["room"] for g in test} & set(rooms), "rooms in train and test"
    noise = NameNoise(table)
    # the same wrong names for every network that is compared
    noisy = lambda graphs, seed: [{**g, "embeddings": noise(g["names"], g["embeddings"], np.random.default_rng([seed, k]))} for k, g in enumerate(graphs)]
    dev_noisy, test_noisy = noisy(dev, 1), noisy(test, 2)
    y_dev, y_test = (np.concatenate([g["y"] for g in x]) for x in (dev, test))
    missed = sum(g["missed"] for g in test)
    a.output.mkdir(parents=True, exist_ok=True)

    if a.baselines:
        thesis, known = thesis_net(test)
        rule = np.concatenate([rules(g) for g in test])
        tree_dev, tree = tuned_rules(train, dev, test)
        rows = {"thesis F1": f1(y_test, thesis, missed), "rules F1": f1(y_test, rule, missed),
                "tuned F1": f1(y_test, tree > best_thresholds(y_dev, tree_dev), missed), "tuned AP": average_precision(y_test, tree, missed)}
        print(f"rooms train/dev/test {len(train)}/{len(dev)}/{len(test)}, test pairs {len(y_test)}, thesis network knows both names in {known}")
        print(f"{'relation':17s}{'test':>6s}{'too far':>8s}" + "".join(f"{k:>11s}" for k in rows))
        for r, n in enumerate(RELATIONS):
            print(f"{n:17s}{int(y_test[:, r].sum()):6d}{missed[r]:8d}" + "".join(f"{v[r]:11.2f}" for v in rows.values()))
        print(f"{'mean':31s}" + "".join(f"{np.nanmean(v):11.3f}" for v in rows.values()))
        json.dump({k: v.tolist() for k, v in rows.items()}, open(a.output / "baselines.json", "w"))
        sys.exit()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = RelationGraphNet(len(RELATIONS), len(PAIR_FEATURES), rounds=a.rounds).to(a.device)
    y = np.concatenate([g["y"] for g in train])
    weight = np.sqrt((len(y) - y.sum(0)) / np.maximum(y.sum(0), 1)).clip(1, 10)
    loss_of = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32, device=a.device))
    steps = a.epochs * int(np.ceil(len(train) / a.batch))
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps, pct_start=0.1)
    best, start = -1, time.time()
    for epoch in range(1, 0 if a.evaluate else a.epochs + 1):
        model.train()
        order, total = rng.permutation(len(train)), 0
        for k in range(0, len(train), a.batch):
            x, target = batch([train[i] for i in order[k:k + a.batch]], a.device, rng, noise=noise if a.name_noise else None)
            loss = loss_of(model(*x), target)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); schedule.step()
            total += loss.item()
        if epoch % 2 and epoch != a.epochs:
            continue
        score = np.mean([np.nanmean(average_precision(y_dev, predict(model, d, a.device), 0)) for d in ((dev, dev_noisy) if a.name_noise else (dev,))])
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "relations": RELATIONS, "rounds": a.rounds, "epoch": epoch}, a.output / "relation_graph_net.pth")
        print(f"epoch {epoch} loss {total / np.ceil(len(train) / a.batch):.4f} dev mAP {score:.3f} {time.time() - start:.0f}s", flush=True)

    checkpoint = torch.load(a.output / "relation_graph_net.pth", map_location=a.device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    # limits that suit true and wrong names
    checkpoint["thresholds"] = best_thresholds(np.concatenate([y_dev, y_dev]), np.concatenate([predict(model, d, a.device) for d in (dev, dev_noisy)]))
    result = {"rounds": a.rounds, "seed": a.seed, "best_epoch": checkpoint.get("epoch"), "relations": RELATIONS, "test_count": (y_test.sum(0) + missed).tolist()}
    for key, graphs, names in (("with names", test, True), ("wrong names", test_noisy, True), ("without names", test, False)):
        s = predict(model, graphs, a.device, names)
        result[key] = {"ap": average_precision(y_test, s, missed).tolist(), "f1": f1(y_test, s > checkpoint["thresholds"], missed).tolist()}
        print(f"{key}: mAP {np.nanmean(result[key]['ap']):.3f}, mean F1 {np.mean(result[key]['f1']):.3f}")
    if not a.evaluate:
        torch.save(checkpoint, a.output / "relation_graph_net.pth")
        json.dump(result, open(a.output / "result.json", "w"), indent=1)
