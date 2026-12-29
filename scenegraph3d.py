import sys
import os
import glob
import multiprocessing as mp
import pickle
import re
import shutil
import trimesh
from scipy.spatial import cKDTree
import json
import cv2
import numpy as np
import tqdm
from concurrent.futures import ThreadPoolExecutor
import torch

from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.data import MetadataCatalog
from detectron2.engine.defaults import DefaultPredictor
from detectron2.utils.visualizer import ColorMode, Visualizer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'Mask2Former')) 
from mask2former import add_maskformer2_config

from masks import load_masks, split_segmentation
from mesh_depth import render_depth
from multi_view_instances import cluster_masks
from utils.scenegraph3d_objects import Objects
from utils.setup_logger import setup_logger
from plot.explorer import write_explorer
from plot.plot_labeled_pointcloud import plot_labeled_pointcloud
from relationship_prediction.predict_graph import predict_relations
from relationship_prediction.relation_net import generate_edge_relationships, load_model
# from utils.open_clip_ import compute_similarity
# from utils.find_clusters import find_best_kmeans_clusters


# the whole generation is doine within this class
class SceneGraph3D:
    def __init__(
        self,
        args, 
        DEBUG: bool,
        SAVE_OBJECTS: bool,
        FORCE_MASK2FORMER: bool,
        SKIP_PROJECTION_VIZ: bool,
        SKIP_FUSED_VOTES_VIZ: bool,
        SAVE_VIZ: bool = True,
        MULTI_VIEW_INSTANCES: bool = False,
        MASKS_PATH: str = None, # masks of tools/segment_frames_sam3.py for the multi-view objects, instead of the panoptic segments
    ):
        mp.set_start_method("spawn", force=True)
        self.logger = setup_logger(DEBUG)
        self.DEBUG = DEBUG
        self.logger.info("SceneGraph3D logger initialized")
        self.args = args
        self.logger.info("Arguments: " + str(args))
        self.SAVE_VIZ = SAVE_VIZ
        self.logger.info("SAVE_VIZ: " + str(SAVE_VIZ))
        self.SAVE_OBJECTS = SAVE_OBJECTS
        self.logger.info("SAVE_OBJECTS: " + str(SAVE_OBJECTS))
        self.MULTI_VIEW_INSTANCES = MULTI_VIEW_INSTANCES
        self.MASKS_PATH = MASKS_PATH
        self.logger.info("MULTI_VIEW_INSTANCES: " + str(MULTI_VIEW_INSTANCES))
        self.FORCE_MASK2FORMER = FORCE_MASK2FORMER
        self.logger.info("FORCE_MASK2FORMER: " + str(FORCE_MASK2FORMER))
        self.SKIP_PROJECTION_VIZ = SKIP_PROJECTION_VIZ
        self.logger.info("SKIP_PROJECTION_VIZ: " + str(SKIP_PROJECTION_VIZ))
        self.SKIP_FUSED_VOTES_VIZ = SKIP_FUSED_VOTES_VIZ
        self.logger.info("SKIP_FUSED_VOTES_VIZ: " + str(SKIP_FUSED_VOTES_VIZ))

        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.logger.info("Device: " + str(self.device))
        args.opts += ["MODEL.DEVICE", str(self.device)]
        self.config = self.setup_config(args)

        self.mask2former_predictor = DefaultPredictor(self.config)
        self.metadata = self.mask2former_predictor.metadata
        
        self.input_frames, self.input_scan_path = self.generate_input_frames()
        self.input_folder_name = self.input_scan_path.split('/')[-2] if self.input_scan_path.endswith('/') else self.input_scan_path.split('/')[-1]
       
        output_scan_path = os.path.join(self.args.output, self.input_folder_name)
        self.full_output_scan_path = os.path.join(output_scan_path, 'full')
        self.plot_output_scan_path = os.path.join(output_scan_path, 'plot')
        self.result_output_scan_path = os.path.join(output_scan_path, 'result')
        self.object_output_scan_path = os.path.join(output_scan_path, 'objects')
        self.number_input_image_paths = len(self.input_frames)
        self.logger.info("Output path: " + output_scan_path)
        self.logger.info("Number image frames: " + str(len(self.input_frames)))

        # two data scan input types are supported: 
        if re.match(r"scene\d{4}_\d{2}", self.input_folder_name):
            self.scan_type = "scannet"
        else:
            self.scan_type = "3dscannerapp"
        self.logger.info("Scan type: " + self.scan_type)
            
    # this is the main function to trigger the whole pipeline
    def generate_3d_scene_graph(self): # main function
        self.processed_frame_paths = self.run_mask2former() # first use Mask2Former to get the panoptic segmentations
        
        # all classes
        self.all_categories = np.unique([segment_info['category_id'] for segments in self.frame_segments.values() for segment_info in segments])
    
        # load the mesh vertices and faces from input scan
        mesh = trimesh.load_mesh(os.path.join(self.input_scan_path, 'export_refined.obj'))
        self.mesh_vertices = np.array(mesh.vertices)
        self.mesh_faces = np.array(mesh.faces)
        # the projection into the images needs the original coordinates of the scan
        self.mesh_vertices_homogeneous = np.hstack((self.mesh_vertices, np.ones((len(self.mesh_vertices), 1))))
        if self.scan_type == "3dscannerapp":
            # phone scans are y-up, everything after this is z-up, as in ScanNet and in the training data of the relation network
            self.mesh_vertices = self.mesh_vertices[:, [0, 2, 1]] * [-1, 1, 1]

        classes_path = os.path.join(self.result_output_scan_path, 'semantic_segmentation.npy')
        observations_path = os.path.join(self.result_output_scan_path, 'mesh_vertices_frame_observations.npz')
        if os.path.exists(classes_path) and os.path.exists(observations_path):
            # progess loading
            self.mesh_vertices_classes = np.load(classes_path)
            with np.load(observations_path) as f:
                frames, observations = f['frames'].tolist(), f['observations']
            self.logger.info("Loaded mesh_vertices_classes progress")
        else:
            # distribute the panoptic segmentations from the images to the mesh vertices and remember in which frames a vertex was observed
            mesh_vertices_votes_global, frames, observations = self.distribute_panoptic_segmentations()

            # this is the final class assignment for each mesh vertex, -1 corresponds to background
            self.mesh_vertices_classes = np.where(mesh_vertices_votes_global.any(axis=1), self.all_categories[mesh_vertices_votes_global.argmax(axis=1)], -1)
    
            # progess saving
            os.makedirs(self.result_output_scan_path, exist_ok=True)
            np.save(classes_path, self.mesh_vertices_classes)
            np.savez(observations_path, frames=np.array(frames), observations=observations)
            self.logger.info("Exported mesh_vertices_classes and mesh_vertices_frame_observations")

        #  metadata pulled from Mask2Former for class names and colors
        self.id_to_class = {i: name for i, name in enumerate(self.metadata.stuff_classes)}
        self.id_to_class[-1] = "background"
        self.id_to_class_color = {i: color for i, color in enumerate(self.metadata.stuff_colors)}
        self.id_to_class_color[-1] = [0, 0, 0] # black

        with open(os.path.join(self.result_output_scan_path, "id_to_name.json"), "w") as json_file:
            json.dump(self.id_to_class, json_file, indent=4)

        # create connected graph from the mesh vertices 
        self.mesh_edges = self.create_graph_edges()

        if self.MULTI_VIEW_INSTANCES:
            # objects from the masks of all frames, the same object has the same id in every frame
            self.objects = self.create_multi_view_objects(frames)
        else:
            self.create_single_view_objects(frames, observations)

        # option to save the objects as .ply files
        if self.SAVE_OBJECTS:
            self.save_object_vertices(self.objects)
        
        
        self.edge_relationships = [["" for _ in range(len(self.objects))] for _ in range(len(self.objects))]
        if self.MULTI_VIEW_INSTANCES:
            # graph network: several relations per pair are possible, and also none
            self.relation_scores = predict_relations([self.mesh_vertices[obj.index_set] for obj in self.objects], [obj.name.split(" #")[0] for obj in self.objects])
            for (i, j), scores in self.relation_scores.items():
                self.edge_relationships[i][j] = ", ".join(scores)
                for a, b in ((i, j), (j, i)):
                    if b not in self.objects[a].neighbors:
                        self.objects[a].neighbors.append(b)
        else:
            coco_name_to_name_simplified = json.load(open("label_mapping/coco_name_to_name_simplified.json", 'r'))
            relation_net_model, name2idx, label2idx, idx2label = load_model("relationship_prediction/relation_model.pth", self.device)
            # both directions of every neighboring pair, predicted in one batch
            pairs = {pair for obj in self.objects for n in obj.neighbors for pair in ((obj.object_id, n), (n, obj.object_id))}
            pairs = sorted(pairs)
            names = [obj.name.split(" #")[0] for obj in self.objects]
            names = [coco_name_to_name_simplified.get(name, name) for name in names] # names outside of COCO stay as they are
            relations = generate_edge_relationships(self.objects, names, pairs, relation_net_model, name2idx, idx2label)
            for (i, j), relation in zip(pairs, relations):
                self.edge_relationships[i][j] = relation

        self.logger.info("Finished generating edge relationships")


        # saving objects into a json file
        if not os.path.exists(self.result_output_scan_path):
            os.makedirs(self.result_output_scan_path, exist_ok=True)
        self.objects_json = [{k: v for k, v in obj.__dict__.items() if v != ''} for obj in self.objects]
        with open(os.path.join(self.result_output_scan_path, 'objects.json'), 'w') as f:
            json.dump(self.objects_json, f, indent=4)
       
        # saving edge relationships into a json file
        self.edge_relationships_json = [[edge for edge in row] for row in self.edge_relationships]
        with open(os.path.join(self.result_output_scan_path, 'edge_relationships.json'), 'w') as f:
            json.dump(self.edge_relationships_json, f, indent=4)

        # plot everything
        self.save_segmented_pointcloud()
        if self.MULTI_VIEW_INSTANCES:
            self.save_explorer(frames)

        return self.objects, self.edge_relationships

    # the room with its scene graph as one web page
    def save_explorer(self, frames):
        with open(os.path.join(self.result_output_scan_path, 'relations.json'), 'w') as f:
            json.dump([{"source": i, "target": j, "relations": scores} for (i, j), scores in self.relation_scores.items()], f, indent=1)
        simplified = json.load(open("label_mapping/coco_name_to_name_simplified.json", 'r'))
        names = [obj.name.split(" #")[0] for obj in self.objects]
        path = os.path.join(self.plot_output_scan_path, 'explorer.html')
        write_explorer(path, self.mesh_vertices, self.mesh_faces, self.vertex_colors(frames),
                       [(simplified.get(name, name), obj.index_set) for name, obj in zip(names, self.objects)], self.relation_scores)
        self.logger.info(f"saved {path}")

    # mean color of every mesh vertex over the images that see it, vertices that no image sees take the color of the nearest one
    def vertex_colors(self, frames):
        total, count = np.zeros((len(self.mesh_vertices), 3)), np.zeros(len(self.mesh_vertices))
        for frame in frames:
            image = cv2.imread(os.path.join(self.input_scan_path, frame + '.jpg'))
            image = cv2.resize(image, None, fx=960 / max(image.shape), fy=960 / max(image.shape), interpolation=cv2.INTER_AREA)
            projections, in_image = self.project_mesh_vertices(frame, image.shape[:2])
            seen = np.abs(self.mesh_depth_at(frame, image.shape[:2], projections) - projections[:, 2]) < 0.03
            x, y = projections[seen, :2].astype(int).T
            vertices = np.flatnonzero(in_image)[seen]
            total[vertices] += image[y, x, ::-1]
            count[vertices] += 1
        colors = total / np.maximum(count, 1)[:, None]
        if 0 < np.count_nonzero(count) < len(count):
            colors[count == 0] = colors[count > 0][cKDTree(self.mesh_vertices[count > 0]).query(self.mesh_vertices[count == 0])[1]]
        return colors.round().astype(np.uint8)

    # objects from connected vertices of one class, split by the frame that shows most instances of the class
    def create_single_view_objects(self, frames, observations):
        # get edge boarders according to naive semantic segmentation oriented instance segmentation, neighbors of same class are assigned neighbors in instance segmentation step
        self.edges_boarders = self.mesh_edges[np.logical_and(self.mesh_vertices_classes[self.mesh_edges[:, 0]] != self.mesh_vertices_classes[self.mesh_edges[:, 1]], 
                                              np.logical_and(self.mesh_vertices_classes[self.mesh_edges[:, 0]] != -1, self.mesh_vertices_classes[self.mesh_edges[:, 1]] != -1))]
        
        # inital creation of 3d scene graph objects
        self.objects = self.create_3dscenegraph_objects()


        if os.path.exists(os.path.join(self.result_output_scan_path, 'split_objects.json')) and True:
            self.logger.info("Loading post double check objects progress")
            # progress loading
            with open(os.path.join(self.result_output_scan_path, 'split_objects.json'), 'r') as f:
                self.objects = [Objects(**obj) for obj in json.load(f)]
        else:
            # best-perspective frame instance segmentation technique
            self.objects = self.duplicate_double_check_mask2former(self.objects, frames, observations)
            # progress saving
            with open(os.path.join(self.result_output_scan_path, 'split_objects.json'), 'w') as f:
                json.dump([obj.__dict__ for obj in self.objects], f, indent=4)
    
        # failed attempt to use kmeans clustering for instance segmentation
        # self.objects = self.duplicate_double_check_kmeans(self.objects)

        # assign lost vertices to nearest object by using BFS
        self.assign_lost_vertices_to_nearest_object(self.objects, self.mesh_edges, self.mesh_vertices_classes)

        # after finishing the full instance segmentation, we can update the neighbors of the objects
        self.update_neighbors(self.objects, self.edges_boarders)

    # objects by clustering the masks of all frames, see multi_view_instances.py
    def create_multi_view_objects(self, frames):
        class_to_id = {name: i for i, name in self.id_to_class.items()}
        frame_of, numbers, class_ids, full_masks, core_masks = [], [], [], [], []
        for f, frame in enumerate(frames):
            for k, (name, full, core) in enumerate(self.visible_masks(frame), 1):
                frame_of.append(f)
                numbers.append(k)
                class_ids.append(class_to_id[name])
                full_masks.append(full)
                core_masks.append(core)
        structure = [self.id_to_class[c].startswith(("wall", "floor", "ceiling-merged")) for c in class_ids]
        owner, tracks = cluster_masks(frame_of, core_masks, len(self.mesh_vertices), full_masks, structure)

        objects = []
        for object_id, track in enumerate(tracks):
            index_set = np.flatnonzero(owner == object_id)
            # every mask votes for its class with the number of vertices it covers
            covered = {m: np.count_nonzero(owner[full_masks[m]] == object_id) for m in track}
            votes = {}
            for m in track:
                votes[class_ids[m]] = votes.get(class_ids[m], 0) + covered[m]
            class_id = max(votes, key=votes.get)
            best_frame = frame_of[max(track, key=covered.get)]

            vertices = self.mesh_vertices[index_set]
            objects.append(Objects(f"{self.id_to_class[class_id]} #{object_id}", object_id, class_id, *vertices.mean(axis=0), *np.ptp(vertices, axis=0),
                                   index_set=index_set, best_perspective_frame=frames[best_frame]))
        with open(os.path.join(self.result_output_scan_path, 'object_frames.json'), 'w') as f:
            json.dump([{"object": obj.name, "masks": {frames[i]: [numbers[m] for m in track if frame_of[m] == i] for i in sorted({frame_of[m] for m in track})}}
                       for obj, track in zip(objects, tracks)], f, indent=1)
        return objects

    # name and visible mesh vertices of every mask in a frame
    # the vertices come twice: for the full mask, and for its safe inner part (no mask borders, stricter depth)
    def visible_masks(self, frame):
        if self.MASKS_PATH:
            masks, names = load_masks(self.MASKS_PATH, frame)
        else:
            panoptic_seg, segments = self.load_panoptic_segmentation(frame)
            masks, names = split_segmentation(panoptic_seg, segments), [self.id_to_class[s['category_id']] for s in segments]
        if not names:
            return []
        shape = masks.shape[1:]
        border = max(shape) // 200
        kernel = np.ones((2 * border + 1, 2 * border + 1), np.uint8)

        projections, in_image = self.project_mesh_vertices(frame, shape)
        depth_error = np.abs(self.mesh_depth_at(frame, shape, projections) - projections[:, 2])
        x, y = projections[:, :2].astype(int).T
        vertices = np.flatnonzero(in_image)
        return [(name, vertices[(mask[y, x] > 0) & (depth_error < 0.05)], vertices[(cv2.erode(mask, kernel)[y, x] > 0) & (depth_error < 0.03)])
                for name, mask in zip(names, masks)]

    # depth of the mesh itself in meters at projected points
    # it fits to the vertices better than the measured depth, which is coarse and blurred at object borders
    def mesh_depth_at(self, frame, image_shape, projections):
        scale = 512 / max(image_shape)
        height, width = round(image_shape[0] * scale), round(image_shape[1] * scale)
        depth_map = render_depth(*self.camera_coordinates(frame, (height, width), image_shape), self.mesh_faces, height, width)
        rows = (projections[:, 1] * height / image_shape[0]).astype(int)
        columns = (projections[:, 0] * width / image_shape[1]).astype(int)
        return depth_map[rows, columns]

    # x and y in pixels of an image of the given shape and the depth of all vertices, also of those outside of the image
    def camera_coordinates(self, frame, shape, image_shape):
        with open(os.path.join(self.full_output_scan_path, frame + '.json'), 'r') as f:
            image_info = json.load(f)
        with np.errstate(divide='ignore', invalid='ignore'):  # vertices exactly beside the camera
            if self.scan_type == "scannet":
                points = self.mesh_vertices_homogeneous @ np.linalg.inv(np.reshape(image_info['Pose'], (4, 4))).T
                x, y, z = np.array(image_info['calibrationColorIntrinsic'])[:3, :3] @ points[:, :3].T
                return x / z * shape[1] / image_shape[1], y / z * shape[0] / image_shape[0], z
            mvp = np.reshape(image_info['projectionMatrix'], (4, 4)) @ np.linalg.inv(np.reshape(image_info['cameraPoseARFrame'], (4, 4)))
            return self.project_points_to_image(self.mesh_vertices_homogeneous, mvp, shape[1], shape[0]).T

    # measured depth in meters at projected points
    def load_depth_at(self, frame, image_shape, projections):
        depth_map = cv2.imread(os.path.join(self.input_scan_path, frame.replace("frame", "depth") + ".png"), cv2.IMREAD_UNCHANGED)
        depth_map = cv2.resize(depth_map, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_NEAREST) # resize to image size
        pixels = projections[:, :2].astype(int)
        return depth_map[pixels[:, 1], pixels[:, 0]] / 1000

    # this function is inspired by the Mask2Former demo script
    def run_mask2former(self): 
        pbar = tqdm.tqdm(
            total=self.number_input_image_paths,
            unit="images"
        )

        processed_frame_paths = [] # saved with no suffix
        self.frame_segments = {} # frame name -> panoptic segment infos
        for frame in self.input_frames:
            frame_path = os.path.join(self.input_scan_path, frame)
            image_path = frame_path + '.jpg'
            image_info_path = frame_path + '.json'
            output_image_path = os.path.join(self.full_output_scan_path, frame)
            inference_output_path = output_image_path + '.pkl'

            if not os.path.exists(inference_output_path) or self.FORCE_MASK2FORMER:
                pbar.set_description(f"Running Mask2Former on image: {frame}")
                pbar.update()

                image_info = json.load(open(image_info_path, 'r'))

                if self.scan_type == "scannet":
                    # in unlikly case some data is missing, we skip the image and remove it from the input frames
                    if not any(key in image_info.keys() for key in ["calibrationColorIntrinsic", "calibrationDepthIntrinsic", "Pose", "depthShift", "depthWidth", "depthHeight", "colorWidth", "colorHeight"]):
                        self.logger.warning(f"{frame}: Frame not in input frames, skipping this image")
                        self.input_frames.remove(frame)
                        continue
                else: # "3dscannerapp"
                    if not any(key in image_info.keys() for key in ["cameraPoseARFrame", "projectionMatrix"]):
                        self.logger.warning(f"{frame}: None of cameraPoseARFrame, projectionMatrix, or mvp found in image info json file, skipping this image")
                        self.input_frames.remove(frame)
                        continue

                
                os.makedirs(self.full_output_scan_path, exist_ok=True)

                # main inference step of Mask2Former
                image = read_image(image_path, format="BGR")
                predictions = self.mask2former_predictor(image)

                self.frame_segments[frame] = predictions["panoptic_seg"][1]

                # BGR to RGB
                image = image[:, :, ::-1]

                # save inference output
                with open(inference_output_path, 'wb') as f:
                    pickle.dump((predictions["panoptic_seg"][0].to(torch.device("cpu")), predictions["panoptic_seg"][1]), f)
                
                # saving image info
                if self.scan_type == "scannet":
                    image_info_relevant = {key: image_info[key] for key in ['calibrationColorIntrinsic', 'calibrationDepthIntrinsic', 'Pose', 'depthShift', 'depthWidth', 'depthHeight', 'colorWidth', 'colorHeight']}
                    with open(output_image_path + '.json', 'w') as f:
                        json.dump(image_info_relevant, f)
                else: # "3dscannerapp" 
                    image_info_relevant = {key: image_info[key] for key in ['cameraPoseARFrame', 'projectionMatrix']}
                    with open(output_image_path + '.json', 'w') as f:
                        json.dump(image_info_relevant, f)
        
                if self.SAVE_VIZ:
                    panoptic_seg, panoptic_seg_info = predictions["panoptic_seg"]
                    visualizer = Visualizer(image, 
                                        MetadataCatalog.get(self.config.DATASETS.TEST[0] if len(self.config.DATASETS.TEST) else "__unused"), 
                                        instance_mode=ColorMode.IMAGE
                                        )
                    vis_output = visualizer.draw_panoptic_seg_predictions(panoptic_seg.to(torch.device("cpu")), panoptic_seg_info)
                    vis_output.save(output_image_path + '.jpg')
                    self.logger.debug(f"Saved visualization to: {output_image_path}.jpg")
                    
            else:
                pbar.set_description(f"Skipping image (inference already saved): {frame}")
                self.frame_segments[frame] = self.load_panoptic_segmentation(frame)[1]
                pbar.update()

            # if everything is successful, add the path to the list of processed images
            processed_frame_paths.append(output_image_path)
        pbar.close()

        self.logger.important("Finished running Mask2former on images")
        return processed_frame_paths

    def load_panoptic_segmentation(self, frame):
        with open(os.path.join(self.full_output_scan_path, frame + '.pkl'), 'rb') as f:
            panoptic_seg, panoptic_seg_info = pickle.load(f)
        return panoptic_seg.numpy(), panoptic_seg_info

    # projects all mesh vertices into a frame of the given image shape
    def project_mesh_vertices(self, frame, image_shape):
        with open(os.path.join(self.full_output_scan_path, frame + '.json'), 'r') as f:
            image_info = json.load(f)
        if self.scan_type == "scannet":
            return self.project_pointcloud_scannet(image_info, image_shape)
        return self.project_pointcloud_3dscannerapp(image_info, image_shape)

    # panoptic segment id under each mesh vertex in a frame, -1 where the vertex is outside of the image
    def vertex_segment_ids(self, frame):
        panoptic_seg, _ = self.load_panoptic_segmentation(frame)
        projections, mask = self.project_mesh_vertices(frame, panoptic_seg.shape)
        pixels = projections[:, :2].astype(int)
        segment_ids = np.full(len(self.mesh_vertices), -1, dtype=np.int32)
        segment_ids[mask] = panoptic_seg[pixels[:, 1], pixels[:, 0]]
        return segment_ids

    # main method for best-persective frame instance segmentation 
    def duplicate_double_check_mask2former(self, objects, frames, observations):
        pbar = tqdm.tqdm(
            total=len(objects),
            unit="objects"
        )

        # number of segments per class and frame
        segments_per_class = {class_id: np.array([sum(s['category_id'] == class_id for s in self.frame_segments[frame]) for frame in frames])
                              for class_id in {obj.class_id for obj in objects}}
        segment_ids_cache = {}

        new_objects = []
        new_objects_id = 0  
        for obj in objects:
            if any(keyword in obj.name.lower().replace('-', ' ').split() for keyword in ["floor", "wall", "table", "ceiling"]):
                print("Skipping floor, wall, table, ceiling")
                obj.object_id = new_objects_id
                obj.name = obj.name + " #" + str(new_objects_id)
                new_objects_id += 1
                new_objects.append(obj)
                pbar.update()
                continue

            # best perspective: most segments of the class, then most vertices in the image, then first frame
            index_set = np.array(obj.index_set)
            vertices_count = np.count_nonzero(observations[index_set], axis=0)
            score = segments_per_class[obj.class_id] * (len(index_set) + 1) + vertices_count
            best_perspective_frame = frames[np.argmax(np.where(vertices_count > 0, score, -1))]
            panoptic_seg_info = self.frame_segments[best_perspective_frame]

            local_class_values = [i for i, _ in enumerate(panoptic_seg_info) if panoptic_seg_info[i]['category_id'] == obj.class_id]
            if len(local_class_values) == 1:
                print("Skipping floor, wall, table, ceiling, or single object")
                obj.object_id = new_objects_id
                obj.name = obj.name + " #" + str(new_objects_id)
                new_objects_id += 1
                new_objects.append(obj)
                pbar.update()
                continue
            pbar.set_description(f"Checking for duplicates (mask2former): {obj.name}")
            pbar.update()    

            # segment id of each vertex in index_set, -1 (never matches) if it is outside of the image
            if best_perspective_frame not in segment_ids_cache:
                segment_ids_cache[best_perspective_frame] = self.vertex_segment_ids(best_perspective_frame)
            point_values = segment_ids_cache[best_perspective_frame][index_set]
            
            # If there are multiple unique values for the object's class, split the object
            self.logger.info(f"Object {obj.name} has multiple segments in the panoptic segmentation.")
            new_object_batch = []
            for value in local_class_values:
                new_index_set = index_set[np.flatnonzero(point_values == value + 1)]
                if len(new_index_set) == 0:
                    continue

                object_id = new_objects_id
                object_class = self.id_to_class[self.mesh_vertices_classes[new_index_set[0]]] + " #" + str(new_objects_id)
                class_id = obj.class_id
                center = np.mean(self.mesh_vertices[new_index_set], axis=0)
                min_coords = np.min(self.mesh_vertices[new_index_set], axis=0)
                max_coords = np.max(self.mesh_vertices[new_index_set], axis=0)
                size_x = max_coords[0] - min_coords[0]
                size_y = max_coords[1] - min_coords[1]
                size_z = max_coords[2] - min_coords[2]

                new_object = Objects(
                    name=object_class, 
                    object_id=object_id, 
                    class_id=class_id, 
                    x=center[0], 
                    y=center[1], 
                    z=center[2],
                    size_x=size_x,
                    size_y=size_y,
                    size_z=size_z,
                    index_set=new_index_set,
                    neighbors=obj.neighbors,
                    relations=obj.relations, 
                    best_perspective_frame=best_perspective_frame
                )
                new_object_batch.append(new_object)
                new_objects_id += 1
            
            # since we split the object, we need to update the neighbors
            for i, obj1 in enumerate(new_object_batch):
                obj1.neighbors = [o.object_id for j, o in enumerate(new_object_batch) if j != i]
            new_objects.extend(new_object_batch)
        
        
        pbar.close()
        return new_objects

    
    def assign_lost_vertices_to_nearest_object(self, objects, mesh_edges, vertices_classes):
        objects_per_class = {class_id: set() for class_id in np.unique([obj.class_id for obj in objects])}
        for obj in objects:
            objects_per_class[obj.class_id].add(obj.object_id)
        object_order = [i for ids in objects_per_class.values() for i in ids]

        # adjacency (CSR) of the edges within one class; classes never mix, so one BFS handles all of them
        edges = mesh_edges[vertices_classes[mesh_edges[:, 0]] == vertices_classes[mesh_edges[:, 1]]]
        sources, targets = edges.ravel(), edges[:, ::-1].ravel()
        targets = targets[np.argsort(sources, kind='stable')]
        degrees = np.bincount(sources, minlength=len(vertices_classes))
        starts = np.cumsum(degrees) - degrees

        owner = np.full(len(vertices_classes), -1)
        position = np.empty(len(vertices_classes), dtype=int)

        def claim(vertices, owners):
            # assign the free vertices, the first claim on a vertex wins
            free = owner[vertices] == -1
            vertices, owners = vertices[free], owners[free]
            order = np.arange(len(vertices))
            position[vertices[::-1]] = order[::-1]
            first = position[vertices] == order
            vertices, owners = vertices[first], owners[first]
            owner[vertices] = owners
            return vertices

        seeds = np.concatenate([np.array(objects[i].index_set, dtype=int) for i in object_order])
        seed_owners = np.repeat(object_order, [len(objects[i].index_set) for i in object_order])
        connected = degrees[seeds] > 0
        frontier = claim(seeds[connected], seed_owners[connected])

        # we grow out the instance proposals using BFS to create instances, one whole level per step
        visited = [frontier]
        while len(frontier):
            counts = degrees[frontier]
            offsets = np.repeat(starts[frontier] - (np.cumsum(counts) - counts), counts) + np.arange(counts.sum())
            frontier = claim(targets[offsets], np.repeat(owner[frontier], counts))
            visited.append(frontier)

        # collecting all vertices that are assigned to the object after BFS growing
        visited = np.concatenate(visited)
        visited = visited[np.argsort(owner[visited], kind='stable')]
        ends = np.cumsum(np.bincount(owner[visited], minlength=len(objects)))
        for obj, vertices in zip(objects, np.split(visited, ends[:-1])):
            obj.index_set = vertices.tolist()

    def distribute_panoptic_segmentations(self):
        pbar = tqdm.tqdm(
            total=self.number_input_image_paths,
            unit="images",
        )

        # final votes to be returned
        mesh_vertices_votes_global = np.zeros((self.mesh_vertices.shape[0], len(self.all_categories)), dtype=int)

        frames = [os.path.basename(path) for path in self.processed_frame_paths]
        # records in which frames each mesh vertex was observed
        observations = np.zeros((self.mesh_vertices.shape[0], len(frames)), dtype=bool)

        # the debug images are drawn and written in the background
        image_writer = ThreadPoolExecutor(max_workers=4)
        images = []

        # iterate over the processed images and project the 3d points into the image and apply panoptic segmentation
        for frame_index, frame in enumerate(frames):
            pbar.set_description(f"Projecting points into image and applying panoptic segmentation: {frame}")
            output_path = os.path.join(self.full_output_scan_path, frame)

            panoptic_seg, panoptic_seg_info = self.load_panoptic_segmentation(frame)

            # project the 3d point cloud into the image and filter out points that are not in the image
            projections_filtered, projections_filtered_mask = self.project_mesh_vertices(frame, panoptic_seg.shape)
            if len(projections_filtered) == 0:
                # we skip the frame if no points were projected
                continue
            observations[:, frame_index] = projections_filtered_mask
            pixels = projections_filtered[:, :2].astype(int)

            # depth values at the projected points
            depth_error = np.abs(self.load_depth_at(frame, panoptic_seg.shape, projections_filtered) - projections_filtered[:, 2])

            # for debugging projected points
            if self.SAVE_VIZ and not self.SKIP_PROJECTION_VIZ:
                colors = np.where((depth_error <= 0.03)[:, None], (0, 0, 255), (228, 228, 228))
                images.append(image_writer.submit(self.save_points_on_image, output_path, '_projections.jpg', pixels, colors, 2))

            # segment under each point, only where the depth matches (+-0.05 meters); 0 means no segment
            segment_ids = panoptic_seg[pixels[:, 1], pixels[:, 0]]
            valid = (segment_ids > 0) & (depth_error < 0.05)

            # add the votes to the global mesh vertices according to the number of classes in the panoptic segmentation 
            # (if there are more classes, the image has more of an overview of the scene -> better segmentation)
            if panoptic_seg_info:
                category_columns = np.searchsorted(self.all_categories, [segment_info['category_id'] for segment_info in panoptic_seg_info])
                vertices = np.flatnonzero(projections_filtered_mask)[valid]
                mesh_vertices_votes_global[vertices, category_columns[segment_ids[valid] - 1]] += len(panoptic_seg_info) ** 2

            # for debugging point classes
            if self.DEBUG:
                point_segments = np.where(valid, segment_ids, -1)
                self.logger.debug(f"number_of_classes: {len(panoptic_seg_info)}")
                self.logger.debug(f"number_of_class_points: {np.sum(point_segments != 0)}")
                if self.SAVE_VIZ and not self.SKIP_FUSED_VOTES_VIZ and panoptic_seg_info:
                    import matplotlib.pyplot as plt
                    colormap = plt.get_cmap("tab20", len(panoptic_seg_info) + 1)
                    colors = np.zeros((len(pixels), 3))
                    colors[valid] = colormap(segment_ids[valid])[:, :3] * 255
                    images.append(image_writer.submit(self.save_points_on_image, output_path, '_fused_votes.jpg', pixels, np.rint(colors), 4))

            pbar.update()
        for image in images:
            image.result() # raises errors from the background
        image_writer.shutdown()
        pbar.close()

        self.logger.important("Finished distributing panoptic segmentations to mesh vertices")
        return mesh_vertices_votes_global, frames, observations

    # draws a filled circle per point on the saved frame, later points cover earlier ones
    def save_points_on_image(self, path, suffix, pixels, colors, radius):
        border = 50 # grey border around the image
        image = cv2.cvtColor(cv2.imread(path + '.jpg'), cv2.COLOR_RGB2BGR)
        image = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT, value=[128, 128, 128])

        stamp = cv2.circle(np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8), (radius, radius), radius, 1, -1)
        dy, dx = np.nonzero(stamp)
        rows = pixels[:, 1, None] + border + dy - radius
        columns = pixels[:, 0, None] + border + dx - radius
        # index of the last point that covers each image pixel
        top = np.full(image.shape[:2], -1)
        np.maximum.at(top, (rows, columns), np.arange(len(pixels))[:, None])
        covered = top >= 0
        image[covered] = colors[top[covered]]

        cv2.imwrite(path + suffix, image)
        self.logger.debug(f"saved {path}{suffix}")

    # handles the case of Scannet input scan
    def project_pointcloud_scannet(self, image_info, image_shape):
        pose = np.array(image_info['Pose']).reshape((4, 4))
        pose = np.linalg.inv(pose)
        points_camera = np.dot(self.mesh_vertices_homogeneous, pose.T)

        K = np.array(image_info['calibrationColorIntrinsic'])[:3, :3]

        # performing projection into image space

        points_2d = (K @ points_camera[:, :3].T).T  # [N, 3]

        points_2d[:, 0] /= points_2d[:, 2]
        points_2d[:, 1] /= points_2d[:, 2]
        points_2d[:, :2] = np.round(points_2d[:, :2]).astype(int) 

        projections_filtered_mask = (
            (points_2d[:, 0] >= 0) & (points_2d[:, 0] < image_shape[1]) &
            (points_2d[:, 1] >= 0) & (points_2d[:, 1] < image_shape[0]) &
            (points_2d[:, 2] > 0)  # Ensure points are in front of the camera
        )

        # Filter points
        projections_filtered = points_2d[projections_filtered_mask]
        

        if self.DEBUG:
            self.logger.debug(f"number_points_projected: {projections_filtered}")

        return projections_filtered, projections_filtered_mask

    # 3D Scanner App case
    def project_pointcloud_3dscannerapp(self, image_info, image_shape):
        # compute the model view projection matrix

        pose = np.array(image_info['cameraPoseARFrame']).reshape((4, 4))
        projection_matrix = np.array(image_info['projectionMatrix']).reshape((4, 4))
        view_matrix = np.linalg.inv(pose)
        mvp = np.dot(projection_matrix, view_matrix)
        
        # project the 3d point cloud and filter out points that are not in the image
        projections = self.project_points_to_image(self.mesh_vertices_homogeneous, mvp, image_shape[1], image_shape[0])
        projections_2d = np.round(projections[:,:2]).astype(int) # round to nearest pixel
        projections[:, :2] = projections_2d # store the z coordinate
        projections_filtered_mask = (projections[:, 0] >= 0) & (projections[:, 0] < image_shape[1]) & (projections[:, 1] >= 0) & (projections[:, 1] < image_shape[0])
        projections_filtered = projections[projections_filtered_mask]

        if self.DEBUG:
            self.logger.debug(f"number_points_projected: {projections_filtered}")

        return projections_filtered, projections_filtered_mask
    
    # creates edges from mesh faces, this would be done differently if input scan would not include a mesh
    def create_graph_edges(self):
        edges = np.vstack([self.mesh_faces[:, [0, 1]], self.mesh_faces[:, [1, 2]], self.mesh_faces[:, [2, 0]]])
        
        # remove double edges 
        edges = np.sort(edges, axis=1).astype(np.int64)
        n = len(self.mesh_vertices)
        return np.stack(np.divmod(np.unique(edges[:, 0] * n + edges[:, 1]), n), axis=1)
    
    # initally creating objects from "islands of vertices" in the mesh, basically naively connecting vertices of the same category
    def create_3dscenegraph_objects(self):

        # only edges that connect two vertices of the same category, without background
        edge_classes = self.mesh_vertices_classes[self.mesh_edges]
        neighbors = {}
        for a, b in self.mesh_edges[(edge_classes[:, 0] == edge_classes[:, 1]) & (edge_classes[:, 0] != -1)].tolist():
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)

        # connected components, without small blobs
        blobs = []
        visited = set()
        for start in neighbors:
            if start in visited:
                continue
            blob = {start}
            queue = [start]
            for v in queue: # the queue grows while we iterate
                for w in neighbors[v]:
                    if w not in blob:
                        blob.add(w)
                        queue.append(w)
            visited |= blob
            if len(blob) > 30:
                blobs.append(list(blob))

        self.logger.info(f"Number of objects found in Graph: {len(blobs)}")

        # create a object for each island of vertices
        objects = [] 
        for i, blob in enumerate(blobs):
            object_id = i
            object_class = self.id_to_class[self.mesh_vertices_classes[blob[0]]]

            class_id = self.mesh_vertices_classes[blob[0]]
            center = np.mean(self.mesh_vertices[blob], axis=0)
            min_coords = np.min(self.mesh_vertices[blob], axis=0)
            max_coords = np.max(self.mesh_vertices[blob], axis=0)
            size_x = max_coords[0] - min_coords[0]
            size_y = max_coords[1] - min_coords[1]
            size_z = max_coords[2] - min_coords[2]

            objects.append(Objects(name=object_class, 
                                   object_id=object_id, 
                                   class_id=class_id, 
                                   x=center[0], 
                                   y=center[1], 
                                   z=center[2],
                                   size_x=size_x,
                                   size_y=size_y,
                                   size_z=size_z,
                                   index_set=blob))
            
        return objects
    

    def update_neighbors(self, objects, edges_borders):
        self.logger.info("Updating neighbors...")

        owner = np.full(len(self.mesh_vertices), -1)
        for obj_id, obj in enumerate(objects):
            owner[obj.index_set] = obj_id

        # each pair of touching objects once, in the order of the edges
        pairs = owner[edges_borders]
        pairs = pairs[(pairs != -1).all(axis=1)]
        _, first = np.unique(pairs[:, 0] * len(objects) + pairs[:, 1], return_index=True)
        for object_id_0, object_id_1 in pairs[np.sort(first)].tolist():
            # add each other as neighbors
            if object_id_1 not in objects[object_id_0].neighbors:
                objects[object_id_0].neighbors.append(object_id_1)
            if object_id_0 not in objects[object_id_1].neighbors:
                objects[object_id_1].neighbors.append(object_id_0)
        
        self.logger.info("Updated neighbors!")

    # not pretty but works
    def save_segmented_pointcloud(self):
        path_full = os.path.join(self.full_output_scan_path, self.input_folder_name)
        path_plot = os.path.join(self.plot_output_scan_path, self.input_folder_name)
        np.save(path_full + '_pointcloud_classes.npy', self.mesh_vertices_classes)

        os.makedirs(self.plot_output_scan_path, exist_ok=True)
        np.save(path_plot + '_pointcloud_classes.npy', self.mesh_vertices_classes)

        self.logger.info("saved pointcloud_classes.npy")

        for path in (path_full, path_plot):
            shutil.copyfile(os.path.join(self.input_scan_path, 'export_refined.obj'), path + '_pointcloud_classes.obj')
        self.logger.info("copied export_refined.obj")
    
        if self.SAVE_VIZ:
            # Load the point cloud
            name = path_plot + '_pointcloud_classes'
            
            edges_single_classes = self.mesh_edges[self.mesh_vertices_classes[self.mesh_edges[:, 0]] == self.mesh_vertices_classes[self.mesh_edges[:, 1]]]
            fig = plot_labeled_pointcloud(self, name, self.mesh_vertices_classes, self.mesh_vertices, edges_single_classes, self.edge_relationships, self.objects, self.id_to_class, self.id_to_class_color)

            # saving the whole graph as a finished backed pointcloud visualization into a html file
            fig.write_html(name + '.html')

            self.logger.info("saved pointcloud visualization html")

    # only for debugging, was used to look object individual vertices
    def save_object_vertices(self, objects):
        # Save each object as a separate .obj file

        os.makedirs(self.object_output_scan_path, exist_ok=True)

        # prevent a mess
        for file in os.listdir(self.object_output_scan_path):
            if file.endswith(".obj"):
                os.remove(os.path.join(self.object_output_scan_path, file))
                self.logger.debug(f"Removed file: {file}")

        for obj in objects:
            if len(obj.index_set) != 0:
                obj_vertices = self.mesh_vertices_homogeneous[obj.index_set, :3] # original coordinates, to match export_refined.obj

                obj_file_path = os.path.join(self.object_output_scan_path, f"{obj.name.replace(' ', '_')}_{len(obj.index_set)}_vertices.obj")
                with open(obj_file_path, 'w') as obj_file:
                    obj_file.writelines(f"v {x} {y} {z}\n" for x, y, z in obj_vertices.tolist())

                self.logger.debug(f"Saved object {obj.name} to {obj_file_path}")
            else:
                self.logger.debug(f"Object {obj.name} has no vertices, skipping saving.")
            
                
    # triggered in main.py to evaluate settings
    def setup_config(self, args):
        # load config from file and command-line arguments
        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)
        cfg.merge_from_file(args.config_file)
        cfg.merge_from_list(args.opts)
        # disable model outputs we don't need, having issues with memory otherwise
        # we both those included in panoptic segmentation
        cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
        cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
        
        cfg.freeze()
        return cfg
    
    # generates the input scope for the pipeline, this list is potentially shortened on inference
    def generate_input_frames(self):
        assert len(self.args.input) == 1, "Only one input directory should be provided"

        if os.path.isdir(self.args.input[0]):
            paths = sorted(glob.glob(os.path.join(self.args.input[0], 'frame_*.jpg')))
            input_frames = [os.path.basename(path).removesuffix('.jpg') for path in paths]
            assert input_frames, f"Provided input directory does not contain any images, check if it is a directory of a scan from '3D Scanner App', the folder only contrains: {os.listdir(self.args.input[0])}"
            
        else:
            raise ValueError("Input does not exist or is not a directory")
        
        return input_frames, self.args.input[0]

    # inspired by code from Dr. Dániel Béla Baráth, thank you!
    def project_points_to_image(self, p0, mvp, image_width, image_height):
        e0 = np.dot(p0, mvp.T)
        pos_z = e0[:, 2]
        e0 = (e0.T / e0[:, 3]).T
        pos_x = e0[:, 0]
        pos_y = e0[:, 1]
        projections = np.zeros([p0.shape[0], 3])
        projections[:, 0] = (0.5 + (pos_x) * 0.5) * image_width
        projections[:, 1] = (1.0 - (0.5 + (pos_y) * 0.5)) * image_height
        projections[:, 2] = pos_z  # Store the z coordinate
        return projections
    
    