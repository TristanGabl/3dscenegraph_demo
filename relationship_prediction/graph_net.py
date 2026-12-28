"""Graph network for relations: objects are nodes, close pairs are directed edges, every relation gets its own yes/no score."""
import torch
import torch.nn as nn


def mlp(*sizes):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.ReLU()]
    return nn.Sequential(*layers)


class RelationGraphNet(nn.Module):
    def __init__(self, n_relations, n_pair_features, n_box_features=5, n_name=512, width=128, rounds=3, dropout=0.2):
        super().__init__()
        self.points = mlp(3, 64, 128, width)
        self.box = nn.BatchNorm1d(n_box_features)
        self.pair = nn.BatchNorm1d(n_pair_features)
        self.name = nn.Linear(n_name, width)
        self.node_in = mlp(2 * width + n_box_features, width)
        self.edge_in = mlp(n_pair_features, width)
        self.edge_rounds = nn.ModuleList(mlp(3 * width, width) for _ in range(rounds))
        self.node_rounds = nn.ModuleList(mlp(3 * width, width) for _ in range(rounds))
        self.out = nn.Sequential(mlp(3 * width, width), nn.Dropout(dropout), nn.Linear(width, n_relations))

    def forward(self, points, boxes, names, pairs, pair_features):
        """points (k, p, 3), boxes (k, 5), names (k, 512; zeros = unknown), pairs (m, 2) source and target -> logits (m, relations)"""
        shape = self.points(points).amax(dim=1)
        node = self.node_in(torch.cat([shape, self.name(names), self.box(boxes)], 1))
        edge = self.edge_in(self.pair(pair_features))
        source, target = pairs.T
        for edge_round, node_round in zip(self.edge_rounds, self.node_rounds):
            edge = edge + edge_round(torch.cat([node[source], edge, node[target]], 1))
            node = node + node_round(torch.cat([node, self.mean(edge, source, len(node)), self.mean(edge, target, len(node))], 1))
        return self.out(torch.cat([node[source], edge, node[target]], 1))

    @staticmethod
    def mean(edge, index, n):
        total = torch.zeros(n, edge.shape[1], device=edge.device).index_add_(0, index, edge)
        count = torch.zeros(n, device=edge.device).index_add_(0, index, torch.ones_like(edge[:, 0]))
        return total / count.clamp(min=1)[:, None]
