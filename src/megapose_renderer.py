# Third Party
import numpy as np
import cv2 as cv
import torch
import json
from typing import Dict, Optional
from pathlib import Path
from PIL import Image

# MegaPose
from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
from megapose.datasets.scene_dataset import CameraData, ObjectData
from megapose.inference.types import ObservationTensor
from megapose.inference.utils import make_detections_from_object_data
from megapose.lib3d.transform import Transform
from megapose.panda3d_renderer import Panda3dLightData
from megapose.panda3d_renderer.panda3d_scene_renderer import Panda3dSceneRenderer
from megapose.utils.conversion import convert_scene_observation_to_panda3d
from megapose.utils.load_model import NAMED_MODELS, load_named_model

def make_object_dataset(meshes_dir: Path) -> RigidObjectDataset:
    rigid_objects = []
    mesh_units = "m"
    object_dirs = meshes_dir.iterdir()
    for object_dir in object_dirs:
        label = object_dir.name
        mesh_path = None
        for fn in object_dir.glob("*"):
            if fn.suffix in {".obj", ".ply", ".glb", ".gltf"}:
                assert not mesh_path, f"there are multiple meshes in the {label} directory"
                mesh_path = fn
        assert mesh_path, f"couldnt find the mesh for {label}"
        rigid_objects.append(RigidObject(label=label, mesh_path=mesh_path, mesh_units=mesh_units))
    rigid_object_dataset = RigidObjectDataset(rigid_objects)
    return rigid_object_dataset

def load_config(json_file_path):
    with open(json_file_path, 'r') as file:
        return json.load(file)

class MegaposeRenderer:
    def __init__(self, image_path: Path, data_dir: Path, config_dir: Path, model_name: str = "megapose-1.0-RGB", optimize: bool = False, num_workers: int = 4, image_batch_size=256, warmup=True, verbose = True):
        self.num_workers = num_workers
        self.data_dir = data_dir
        self.config = load_config(Path(config_dir / "megapose_config.json").absolute())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.object_dataset: RigidObjectDataset = make_object_dataset(Path(data_dir / "models").absolute())
        model_tuple = self.load_model(model_name)
        self.model_info = model_tuple[0]
        self.model = model_tuple[1]
        self.model.eval()
        self.model.bsz_images = image_batch_size
        self.set_intrinsics(self.config)
        self.renderer = Panda3dSceneRenderer(self.object_dataset)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        self.optimize = optimize
        self.warmup = warmup

        self.img = np.array(Image.open(image_path.resolve()))
        self.img = cv.cvtColor(self.img, cv.COLOR_RGB2BGR)

        self.labels = self.config['labels']
        self.verbose = verbose

        self.detections = None
        self.clicks = None

    def load_model(self, model_name):
        return NAMED_MODELS[model_name], load_named_model(model_name, self.object_dataset, n_workers=self.num_workers).to(self.device)

    def estimate_pose(self, coarse_estimates=None):
        '''
        Estimates the pose of the object in the image.
        '''
        import time
        t = time.time()
        depth = None

        # Inference
        detections = self.make_detections(self.labels, self.detections) if self.detections is not None else None
        observation = self.make_observation_tensor(self.img, depth)

        # Move to device only if we're actually on CUDA
        if self.device.type == "cuda":
            if detections is not None:
                detections = detections.cuda()
            observation = observation.cuda()

        inference_params = self.model_info['inference_parameters'].copy()
        inference_params['n_refiner_iterations'] = self.config['megapose']['refinerIterations']
        output, extra_data = self.model.run_inference_pipeline(
            observation, detections=detections, **inference_params, coarse_estimates=coarse_estimates
        )
        inference_time = time.time() - t

        if self.verbose:
            print('Timings:')
            print(f'\tInference: {int(inference_time * 1000)} ms')
            dict = {
                'Coarse': 'coarse',
                'Refiner': 'refiner_all_hypotheses',
                'Scoring': 'scoring'
            }
            for k in dict:
                v = dict[k]
                if v in extra_data and 'data' in extra_data[v] and extra_data[v]['data'] is not None:
                    print(f'\t{k}')
                    print(f'\t\t\tTotal time: {int(extra_data[v]["data"]["time"] * 1000)}ms')
                    if 'render_time' in extra_data[v]['data']:
                        print(f'\t\t\tRender time: {int(extra_data[v]["data"]["render_time"] * 1000)}ms')

        poses = output.poses.cpu().numpy()
        poses.reshape(len(poses), 16).tolist()
        return poses

    def visualize(self, poses):
        '''
        Renders the meshes with the estimated pose.
        '''
        poses = np.array(poses).reshape((-1, 4, 4))
        
        camera_data = CameraData()
        camera_data.K = self.camera_data.K
        camera_data.resolution = self.camera_data.resolution
        camera_data.TWC = Transform(np.eye(4))

        object_datas = []
        for label, pose in zip(self.labels, poses):
            print(label, pose)
            object_datas.append(ObjectData(label=label, TWO=Transform(pose)))

        camera_data, object_datas = convert_scene_observation_to_panda3d(camera_data, object_datas)

        light_datas = [
            Panda3dLightData(
                light_type="ambient",
                color=((1.0, 1.0, 1.0, 1)),
            ),
        ]

        renderings = self.renderer.render_scene(
            object_datas,
            [camera_data],
            light_datas,
            render_depth=False,
            render_binary_mask=False,
            render_normals=False,
            copy_arrays=True,
        )[0]

        return renderings.rgb

    def make_detections(self, labels, detections):
        result = []
        for label, detection in zip(labels, detections):
            o = ObjectData(label)
            o.bbox_modal = detection
            result.append(o)

        return make_detections_from_object_data(result)

    def make_observation_tensor(self, image: np.ndarray, depth: Optional[np.ndarray]=None) -> ObservationTensor:
        '''
        Create an observation tensor from an image and a potential depth image
        '''
        return ObservationTensor.from_numpy(image, depth, self.camera_data.K)


    def set_intrinsics(self, config) -> None:
        '''
        Set the camera intrinsics from the config file.
        '''
        px = config['camera']['px']
        py = config['camera']['py']
        u0 = config['camera']['u0']
        v0 = config['camera']['v0']
        height = config['height']
        width = config['width']
        
        self.camera_data = self.make_camera_data({
            'K': np.asarray([
                [px, 0.0, u0],
                [0.0, py, v0],
                [0.0, 0.0, 1.0]
            ]),
            'h': height,
            'w': width
        })

    def make_camera_data(self, camera_data: Dict) -> CameraData:
        '''
        Create a camera representation that is understandable by megapose.
        camera_data: A dict containing the keys K, h, w
        K is the 3x3 intrinsics matrix
        h and w are the input image resolution.

        Returns a CameraData object, to be given to megapose.
        '''
        c = CameraData()
        c.K = camera_data['K']
        c.resolution = (camera_data['h'], camera_data['w'])
        print(c)
        c.z_near = 0.001
        c.z_far = 100000
        return c
    
    def render(self, out_name, save=False):
        '''
        Overlays the rendering with the estimated pose on the image and displays it.
        '''
        self.set_detection()
        print('Estimating pose...')
        poses = self.estimate_pose()
        print('Poses:', poses)

        print('Rendering...')
        rendering = self.visualize(poses)
        cv.displayOverlay('Original', "", 1)
        cv.imshow('Original', self.img)
        
        mask = np.any(rendering != 0, axis=-1)
        self.img[mask] = rendering[mask]
        cv.imshow('Overlayed rendering', self.img)

        if save:
            results_dir = (Path(self.data_dir) / "results")
            results_dir.mkdir(parents=True, exist_ok=True)
            out_path = results_dir / out_name

            ok = cv.imwrite(str(out_path), self.img)
            if not ok:
                raise IOError(f"Failed to write image to: {out_path}")
            else:
                print(f"[INFO] Saved overlay to: {out_path}")

        print("[INFO] Press 'ESC' in the window to quit.")

        while True:
            key = cv.waitKey(1) & 0xFF
            if key == 27:  # 'q' or ESC
                break

        cv.destroyAllWindows()
        return

    def set_detection(self):
        """
        Sets the detection by allowing the user to click the upper left and bottom right corners of the bounding box on the image.
        """
        window_name = 'Original'
        cv.namedWindow(window_name)
        cv.imshow(window_name, self.img)
        cv.displayOverlay(window_name, "Click upper left corner, then bottom right corner.")

        self.clicks = []
        self.selection_complete = False

        def mouse_callback(event, x, y, flags, param):
            if event == cv.EVENT_LBUTTONDOWN:
                self.clicks.append((x, y))
                if len(self.clicks) == 1:
                    cv.displayOverlay(window_name, "Click the bottom right corner.")
                elif len(self.clicks) == 2:
                    temp_img = self.img.copy()
                    cv.rectangle(temp_img, self.clicks[0], self.clicks[1], (0, 255, 0), 2)
                    cv.imshow(window_name, temp_img)
                    cv.displayOverlay(window_name, "Cooking...")
                    
                    self.detections = [self.clicks[0] + self.clicks[1]]
                    print(f"[INFO] Detection set to: {self.detections}")
                    self.selection_complete = True

        cv.setMouseCallback(window_name, mouse_callback)

        while not self.selection_complete:
            cv.imshow(window_name, self.img)
            cv.waitKey(1)
            if self.selection_complete:
                break       

    def shutdown(self):
        """
        Cleanup to ensure background Panda3D batch renderer
        processes are stopped so the interpreter can exit cleanly.
        """
        def _stop(obj):
            try:
                if obj is None:
                    return
                if hasattr(obj, "stop"):
                    obj.stop()
                if hasattr(obj, "close"):
                    obj.close()
            except Exception:
                pass

        _stop(getattr(self, "renderer", None))

        mdl = getattr(self, "model", None)
        if mdl is not None:
            _stop(getattr(mdl, "renderer", None))
            _stop(getattr(mdl, "coarse_model", None))
            _stop(getattr(mdl, "refiner_model", None))

            try:
                _stop(getattr(mdl.coarse_model, "renderer", None))
            except Exception:
                pass
            try:
                _stop(getattr(mdl.refiner_model, "renderer", None))
            except Exception:
                pass


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Run MegaPose Renderer on an input image.")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image relative to the data directory."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to the data directory (default: moAI/data/)."
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Path to the configuration directory (default: moAI/config/)."
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="rendering.jpg",
        help="Output filename (saved inside <data_dir>/results)."
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else (Path(__file__).resolve().parent / ".." / "data").resolve()
    config_dir = Path(args.config_dir) if args.config_dir else (Path(__file__).resolve().parent / ".." / "config").resolve()

    mp_renderer = MegaposeRenderer(Path(args.image), data_dir, config_dir)
    mp_renderer.render(out_name=args.output, save=True)
    mp_renderer.shutdown()