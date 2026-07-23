"""SMPLest-X inference wrapper with shared-beta temporal consistency."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

from utils.file_io import ensure_dir, find_frame_dirs
from core.smplx_bbox_selection import (
    BboxSelectionResult,
    load_frame_foreground_mask,
    select_yolo_bbox,
)
from core.smplx_paths import (
    find_frame_source_image,
    human_model_files_dir,
    resolve_data_dir,
    resolve_path,
    resolve_repo_root,
    validate_human_model_files,
)


def _ensure_vendor_packages():
    try:
        from utils.vendor_path import ensure_vendor_path
        ensure_vendor_path()
    except Exception:
        pass


class SMPLestXEstimator:
    """Run SMPLest-X on FreeOrbit4D source frames and enforce shared shape (beta)."""

    def __init__(self,
                 repo_root: str,
                 ckpt_name: str = 'smplest_x_h',
                 device: str = 'cuda',
                 detection_conf: float = 0.5,
                 bbox_select: str = 'largest',
                 bbox_min_mask_iou: float = 0.0,
                 bbox_tiebreak: str = 'area',
                 shared_beta_method: str = 'median',
                 use_shared_beta: bool = True,
                 refine_poses: bool = True,
                 pose_refine_steps: int = 30,
                 pose_refine_lr: float = 1e-2):
        self.repo_root = resolve_repo_root(repo_root)
        self.ckpt_name = ckpt_name
        self.device = device
        self.detection_conf = detection_conf
        self.bbox_select = bbox_select
        self.bbox_min_mask_iou = bbox_min_mask_iou
        self.bbox_tiebreak = bbox_tiebreak
        self.shared_beta_method = shared_beta_method
        self.use_shared_beta = use_shared_beta
        self.refine_poses = refine_poses
        self.pose_refine_steps = pose_refine_steps
        self.pose_refine_lr = pose_refine_lr

        self._tester = None
        self._detector = None
        self._smplx_model = None
        self._cfg = None
        self._transform = transforms.ToTensor()

    @staticmethod
    def _is_generative_models_path(path: str) -> bool:
        norm = os.path.normpath(path)
        return os.path.basename(norm) == 'generative-models'

    @contextmanager
    def _smplest_x_context(self) -> Iterator[None]:
        """Isolate SMPLest-X imports from generative-models/main and project utils."""
        repo = self.repo_root
        project_root = repo.parent.parent
        generative_root = project_root / 'generative-models'
        project_utils = project_root / 'utils'

        saved_path = sys.path.copy()
        restored_modules: Dict[str, object] = {}

        for name in list(sys.modules):
            if (
                name in {'utils', 'main', 'datasets', 'human_models', 'smplx'}
                or name.startswith('utils.')
                or name.startswith('main.')
                or name.startswith('datasets.')
                or name.startswith('human_models.')
                or name.startswith('smplx.')
            ):
                restored_modules[name] = sys.modules.pop(name)

        repo_str = str(repo)
        project_root_str = str(project_root.resolve())
        vendor_str = str(project_root / '.vendor_py')
        try:
            filtered_path = []
            for entry in saved_path:
                if not entry:
                    filtered_path.append(entry)
                    continue
                try:
                    norm = os.path.normpath(os.path.abspath(entry))
                except OSError:
                    filtered_path.append(entry)
                    continue
                if norm in {repo_str, project_root_str}:
                    continue
                if self._is_generative_models_path(entry):
                    continue
                if vendor_str and norm == os.path.normpath(vendor_str):
                    continue
                filtered_path.append(entry)
            path_prefix = [repo_str]
            if os.path.isdir(vendor_str):
                path_prefix.append(vendor_str)
            sys.path = [*path_prefix, *filtered_path]
            yield
        finally:
            sys.path = saved_path
            for name in list(sys.modules):
                if name in restored_modules:
                    continue
                mod = sys.modules.get(name)
                if mod is None:
                    continue
                mod_file = getattr(mod, '__file__', None)
                if mod_file is None:
                    continue
                mod_path_str = str(Path(mod_file).resolve())
                if repo_str in mod_path_str or (
                    (name == 'main' or name.startswith('main.'))
                    and str(generative_root) not in mod_path_str
                    and repo_str in mod_path_str
                ) or (
                    (name == 'utils' or name.startswith('utils.'))
                    and str(project_utils) not in mod_path_str
                    and repo_str in mod_path_str
                ):
                    sys.modules.pop(name, None)
            sys.modules.update(restored_modules)

    def _move_smplx_layers_to_device(self):
        device = torch.device(self.device)
        for gender in self._smplx_model.layer:
            self._smplx_model.layer[gender] = self._smplx_model.layer[gender].to(device)

    def validate_setup(self, data_dir: str, frame_ids: Optional[List[str]] = None):
        """Preflight checks before running SMPLest-X inference."""
        validate_human_model_files(self.repo_root)

        ckpt = self.repo_root / 'pretrained_models' / self.ckpt_name / f'{self.ckpt_name}.pth.tar'
        if not ckpt.is_file():
            raise FileNotFoundError(
                f'SMPLest-X checkpoint not found: {ckpt}. '
                f'Run: bash scripts/download_smplx_checkpoints.sh'
            )

        yolo = self.repo_root / 'pretrained_models' / 'yolov8x.pt'
        if not yolo.is_file():
            raise FileNotFoundError(
                f'YOLOv8x detector not found: {yolo}. '
                f'Run: bash scripts/download_smplx_checkpoints.sh'
            )

        prepared = resolve_data_dir(data_dir)
        frame_ids = frame_ids or find_frame_dirs(str(prepared))
        if not frame_ids:
            raise ValueError(f'No frame directories found under {prepared}')

        find_frame_source_image(prepared, frame_ids[0])

    def _init_smplx_body_model(self):
        """Initialize SMPLX singleton and cache on self._smplx_model.

        Caller must already be inside _smplest_x_context() so the singleton
        survives until SMPLest-X model construction (module.py calls SMPLX()).
        """
        if self._smplx_model is not None:
            self._move_smplx_layers_to_device()
            return

        from human_models.human_models import SMPLX

        validate_human_model_files(self.repo_root)
        human_model_path = str(human_model_files_dir(self.repo_root))
        self._smplx_model = SMPLX(human_model_path)
        self._move_smplx_layers_to_device()

    def load_smplx_layer_only(self):
        """Load only the SMPL-X body model (no SMPLest-X network or detector)."""
        if self._smplx_model is not None:
            self._move_smplx_layers_to_device()
            return

        _ensure_vendor_packages()

        with self._smplest_x_context():
            self._init_smplx_body_model()

    def load_model(self):
        """Load SMPLest-X network, detector, and SMPL-X layer."""
        if self._tester is not None:
            return

        _ensure_vendor_packages()

        with self._smplest_x_context():
            from main.base import Tester
            from main.config import Config as SMPLestConfig
            from ultralytics import YOLO

            validate_human_model_files(self.repo_root)

            config_path = self.repo_root / 'pretrained_models' / self.ckpt_name / 'config_base.py'
            if not config_path.exists():
                fallback = self.repo_root / 'configs' / f'config_{self.ckpt_name}.py'
                if fallback.exists():
                    ensure_dir(config_path.parent)
                    config_path.write_text(fallback.read_text())
                else:
                    raise FileNotFoundError(
                        f"SMPLest-X config not found at {config_path}. "
                        f"Run: bash scripts/download_smplx_checkpoints.sh"
                    )

            checkpoint_path = self.repo_root / 'pretrained_models' / self.ckpt_name / f'{self.ckpt_name}.pth.tar'
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"SMPLest-X checkpoint not found at {checkpoint_path}. "
                    f"Run: bash scripts/download_smplx_checkpoints.sh"
                )

            cfg = SMPLestConfig.load_config(str(config_path))
            human_model_path = str(human_model_files_dir(self.repo_root))
            cfg.update_config({
                'model': {
                    'pretrained_model_path': str(checkpoint_path.resolve()),
                    'human_model_path': human_model_path,
                },
                'inference': {
                    'detection': {
                        'model_path': str((self.repo_root / 'pretrained_models' / 'yolov8x.pt').resolve()),
                    },
                },
                'log': {
                    'exp_name': 'freeorbit4d_smplx',
                    'log_dir': str((self.repo_root / 'outputs' / 'freeorbit4d_smplx' / 'log').resolve()),
                },
            })
            cfg.prepare_log()

            self._cfg = cfg
            # Init SMPLX in this same context; nested load_smplx_layer_only() would
            # tear down the singleton before _make_model() calls SMPLX().
            self._init_smplx_body_model()

            self._tester = Tester(cfg)
            self._tester._make_model()

            bbox_model = str((self.repo_root / 'pretrained_models' / 'yolov8x.pt').resolve())
            self._detector = YOLO(bbox_model)

    def _select_detection_bbox(
        self,
        yolo_bbox: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, BboxSelectionResult]:
        return select_yolo_bbox(
            yolo_bbox,
            mask,
            mode=self.bbox_select,
            min_mask_iou=self.bbox_min_mask_iou,
            tiebreak=self.bbox_tiebreak,
        )

    def _infer_single_image(
        self,
        img_path: str,
        mask: Optional[np.ndarray] = None,
    ) -> Optional[Dict]:
        """Run SMPLest-X on one image and return raw network outputs."""
        with self._smplest_x_context():
            from utils.data_utils import load_img, process_bbox, generate_patch_image

            original_img = load_img(str(resolve_path(img_path)))
            img_h, img_w = original_img.shape[:2]

            yolo_bbox = self._detector.predict(
                original_img,
                device=self.device,
                classes=0,
                conf=self.detection_conf,
                save=False,
                verbose=False,
            )[0].boxes.xyxy.detach().cpu().numpy()

            yolo_bbox, selection = self._select_detection_bbox(yolo_bbox, mask)
            if len(yolo_bbox) < 1:
                return None

            yolo_bbox_xywh = np.array([
                yolo_bbox[0][0], yolo_bbox[0][1],
                abs(yolo_bbox[0][2] - yolo_bbox[0][0]),
                abs(yolo_bbox[0][3] - yolo_bbox[0][1]),
            ], dtype=np.float64)

            bbox = process_bbox(
                bbox=yolo_bbox_xywh,
                img_width=img_w,
                img_height=img_h,
                input_img_shape=self._cfg.model.input_img_shape,
                ratio=getattr(self._cfg.data, 'bbox_ratio', 1.25),
            )

            patch, _, _ = generate_patch_image(
                cvimg=original_img,
                bbox=bbox,
                scale=1.0,
                rot=0.0,
                do_flip=False,
                out_shape=self._cfg.model.input_img_shape,
            )

            img_tensor = self._transform(patch.astype(np.float32)) / 255.0
            img_tensor = img_tensor.to(self.device)[None, :, :, :]

            with torch.no_grad():
                out = self._tester.model({'img': img_tensor}, {}, {}, 'test')

            def to_np(key):
                val = out[key]
                if isinstance(val, torch.Tensor):
                    return val.detach().cpu().numpy()[0]
                return val

            focal = np.array([
                self._cfg.model.focal[0] / self._cfg.model.input_body_shape[1] * bbox[2],
                self._cfg.model.focal[1] / self._cfg.model.input_body_shape[0] * bbox[3],
            ], dtype=np.float32)
            princpt = np.array([
                self._cfg.model.princpt[0] / self._cfg.model.input_body_shape[1] * bbox[2] + bbox[0],
                self._cfg.model.princpt[1] / self._cfg.model.input_body_shape[0] * bbox[3] + bbox[1],
            ], dtype=np.float32)

            return {
                'beta': to_np('smplx_shape').astype(np.float32),
                'root_pose': to_np('smplx_root_pose').astype(np.float32),
                'body_pose': to_np('smplx_body_pose').astype(np.float32),
                'lhand_pose': to_np('smplx_lhand_pose').astype(np.float32),
                'rhand_pose': to_np('smplx_rhand_pose').astype(np.float32),
                'jaw_pose': to_np('smplx_jaw_pose').astype(np.float32),
                'expression': to_np('smplx_expr').astype(np.float32),
                'cam_trans': to_np('cam_trans').astype(np.float32),
                'joints_cam': to_np('smplx_joint_cam').astype(np.float32),
                'mesh_cam': to_np('smplx_mesh_cam').astype(np.float32),
                'focal': focal,
                'princpt': princpt,
                'bbox_xywh': yolo_bbox_xywh.astype(np.float32),
                'bbox_processed': np.array(bbox, dtype=np.float32),
                'image_size': np.array([img_h, img_w], dtype=np.int32),
                'bbox_select_mode': np.array(selection.mode),
                'bbox_select_iou': np.float32(selection.iou),
                'bbox_select_coverage': np.float32(selection.coverage),
                'bbox_select_fallback': np.array(bool(selection.fallback_used)),
            }

    def _forward_smplx(self,
                       beta: np.ndarray,
                       root_pose: np.ndarray,
                       body_pose: np.ndarray,
                       lhand_pose: np.ndarray,
                       rhand_pose: np.ndarray,
                       jaw_pose: np.ndarray,
                       expression: np.ndarray,
                       cam_trans: np.ndarray,
                       requires_grad: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Run SMPL-X forward pass and return mesh + joints in camera space."""
        layer = self._smplx_model.layer['neutral']
        zero_pose = torch.zeros((1, 3), device=self.device)

        def t(x):
            tt = torch.from_numpy(x.astype(np.float32)).to(self.device)
            if tt.ndim == 1:
                tt = tt.unsqueeze(0)
            tt.requires_grad_(requires_grad)
            return tt

        output = layer(
            betas=t(beta),
            global_orient=t(root_pose),
            body_pose=t(body_pose),
            left_hand_pose=t(lhand_pose),
            right_hand_pose=t(rhand_pose),
            jaw_pose=t(jaw_pose),
            leye_pose=zero_pose,
            reye_pose=zero_pose,
            expression=t(expression),
            transl=t(cam_trans),
        )

        mesh = output.vertices[0]
        joints = output.joints[0, self._smplx_model.joint_idx, :]

        if requires_grad:
            return mesh, joints

        return mesh.detach().cpu().numpy(), joints.detach().cpu().numpy()

    def _refine_pose_with_shared_beta(self, raw: Dict, shared_beta: np.ndarray) -> Dict:
        """Refine per-frame pose with fixed shared beta via short vertex fitting."""
        root = torch.from_numpy(raw['root_pose'].astype(np.float32)).to(self.device).unsqueeze(0)
        body = torch.from_numpy(raw['body_pose'].astype(np.float32)).to(self.device).unsqueeze(0)
        lhand = torch.from_numpy(raw['lhand_pose'].astype(np.float32)).to(self.device).unsqueeze(0)
        rhand = torch.from_numpy(raw['rhand_pose'].astype(np.float32)).to(self.device).unsqueeze(0)
        jaw = torch.from_numpy(raw['jaw_pose'].astype(np.float32)).to(self.device).unsqueeze(0)
        expr = torch.from_numpy(raw['expression'].astype(np.float32)).to(self.device).unsqueeze(0)
        cam_trans = torch.from_numpy(raw['cam_trans'].astype(np.float32)).to(self.device).unsqueeze(0)
        beta_t = torch.from_numpy(shared_beta.astype(np.float32)).to(self.device).unsqueeze(0)

        target_mesh = torch.from_numpy(raw['mesh_cam'].astype(np.float32)).to(self.device)

        params = [root, body, lhand, rhand, jaw, cam_trans]
        for p in params:
            p.requires_grad_(True)

        optimizer = torch.optim.Adam(params, lr=self.pose_refine_lr)
        layer = self._smplx_model.layer['neutral']
        zero_pose = torch.zeros((1, 3), device=self.device)

        for _ in range(self.pose_refine_steps):
            optimizer.zero_grad()
            output = layer(
                betas=beta_t,
                global_orient=root,
                body_pose=body,
                left_hand_pose=lhand,
                right_hand_pose=rhand,
                jaw_pose=jaw,
                leye_pose=zero_pose,
                reye_pose=zero_pose,
                expression=expr,
                transl=cam_trans,
            )
            loss = torch.mean((output.vertices[0] - target_mesh) ** 2)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            output = layer(
                betas=beta_t,
                global_orient=root,
                body_pose=body,
                left_hand_pose=lhand,
                right_hand_pose=rhand,
                jaw_pose=jaw,
                leye_pose=zero_pose,
                reye_pose=zero_pose,
                expression=expr,
                transl=cam_trans,
            )
            mesh = output.vertices[0].cpu().numpy()
            joints = output.joints[0, self._smplx_model.joint_idx, :].cpu().numpy()

        refined = dict(raw)
        refined.update({
            'beta': shared_beta.astype(np.float32),
            'root_pose': root.detach().cpu().numpy()[0].astype(np.float32),
            'body_pose': body.detach().cpu().numpy()[0].astype(np.float32),
            'lhand_pose': lhand.detach().cpu().numpy()[0].astype(np.float32),
            'rhand_pose': rhand.detach().cpu().numpy()[0].astype(np.float32),
            'jaw_pose': jaw.detach().cpu().numpy()[0].astype(np.float32),
            'cam_trans': cam_trans.detach().cpu().numpy()[0].astype(np.float32),
            'mesh_cam': mesh.astype(np.float32),
            'joints_cam': joints.astype(np.float32),
            'shared_beta': shared_beta.astype(np.float32),
        })
        return refined

    def _compute_shared_beta(self, betas: List[np.ndarray]) -> np.ndarray:
        stacked = np.stack(betas, axis=0)
        if self.shared_beta_method == 'mean':
            return stacked.mean(axis=0)
        return np.median(stacked, axis=0)

    def process_frame(self, data_dir: str, frame_id: str) -> Optional[Dict]:
        """Run raw inference on one frame and save to smplx/{frame_id}_smplx_raw.npz."""
        prepared = resolve_data_dir(data_dir)
        try:
            img_path = find_frame_source_image(prepared, frame_id)
        except FileNotFoundError:
            return None

        mask = None
        if self.bbox_select == 'mask_iou':
            mask = load_frame_foreground_mask(prepared, frame_id)

        raw = self._infer_single_image(str(img_path), mask=mask)
        if raw is None:
            return None

        out_dir = ensure_dir(prepared / frame_id / 'smplx')
        raw_path = out_dir / f'{frame_id}_smplx_raw.npz'
        np.savez(str(raw_path), **raw)
        return raw

    def finalize_sequence(self, data_dir: str, frame_ids: List[str]) -> np.ndarray:
        """Apply shared beta and optional pose refinement; save smplx/{frame_id}_smplx.npz."""
        prepared = resolve_data_dir(data_dir)
        raws = []
        valid_ids = []

        for frame_id in frame_ids:
            raw_path = prepared / frame_id / 'smplx' / f'{frame_id}_smplx_raw.npz'
            if not raw_path.exists():
                continue
            data = np.load(raw_path, allow_pickle=True)
            raws.append({k: data[k] for k in data.files})
            valid_ids.append(frame_id)

        if not raws:
            raise RuntimeError('No SMPL-X raw outputs found for shared-beta fitting.')

        shared_beta = self._compute_shared_beta([r['beta'] for r in raws])

        clip_dir = ensure_dir(prepared / 'smplx')
        np.savez(str(clip_dir / 'shared_beta.npz'), beta=shared_beta, frame_ids=np.array(valid_ids))

        # #region agent log
        try:
            import json, time
            _log_path = Path(__file__).resolve().parent.parent.parent / 'FreeOrbit4D' / '.cursor' / 'debug-dbc40a.log'
            _beta_spread = float(np.mean([np.linalg.norm(r['beta'] - shared_beta) for r in raws]))
            with open(_log_path, 'a', encoding='utf-8') as _lf:
                _lf.write(json.dumps({
                    'sessionId': 'dbc40a', 'runId': 'estimator', 'hypothesisId': 'H2',
                    'location': 'smplx_estimator.py:finalize_sequence',
                    'message': 'finalize_sequence mode flags',
                    'data': {
                        'refine_poses': self.refine_poses,
                        'use_shared_beta': self.use_shared_beta,
                        'n_frames': len(valid_ids),
                        'beta_raw_vs_shared_l2_mean': _beta_spread,
                    },
                    'timestamp': int(time.time() * 1000),
                }) + '\n')
        except Exception:
            pass
        # #endregion

        export_meshes = getattr(self, 'export_meshes', True)
        faces = None
        if export_meshes:
            from core.smplx_export import export_frame_mesh_from_npz, load_smplx_faces
            faces = load_smplx_faces(str(self.repo_root))

        if self.refine_poses:
            print(
                f'  Pose refinement: {len(valid_ids)} frame(s), '
                f'{self.pose_refine_steps} steps each'
            )
        frame_iter = zip(valid_ids, raws)
        if self.refine_poses:
            frame_iter = tqdm(
                list(frame_iter),
                desc='Pose refinement',
                unit='frame',
            )

        for frame_id, raw in frame_iter:
            if self.refine_poses:
                refined = self._refine_pose_with_shared_beta(raw, shared_beta)
            else:
                mesh, joints = self._forward_smplx(
                    shared_beta,
                    raw['root_pose'], raw['body_pose'], raw['lhand_pose'], raw['rhand_pose'],
                    raw['jaw_pose'], raw['expression'], raw['cam_trans'],
                )
                refined = dict(raw)
                refined.update({
                    'beta': shared_beta.astype(np.float32),
                    'shared_beta': shared_beta.astype(np.float32),
                    'mesh_cam': mesh.astype(np.float32),
                    'joints_cam': joints.astype(np.float32),
                })

            out_dir = ensure_dir(prepared / frame_id / 'smplx')
            out_path = out_dir / f'{frame_id}_smplx.npz'
            np.savez(str(out_path), **refined)

            # #region agent log
            if frame_id == valid_ids[0]:
                try:
                    import json, time
                    _log_path = Path(__file__).resolve().parent.parent.parent / 'FreeOrbit4D' / '.cursor' / 'debug-dbc40a.log'
                    _raw_mesh = np.asarray(raw['mesh_cam'], dtype=np.float32)
                    _fin_mesh = np.asarray(refined['mesh_cam'], dtype=np.float32)
                    with open(_log_path, 'a', encoding='utf-8') as _lf:
                        _lf.write(json.dumps({
                            'sessionId': 'dbc40a', 'runId': 'estimator', 'hypothesisId': 'H3',
                            'location': 'smplx_estimator.py:finalize_frame0',
                            'message': 'frame0 raw vs finalized mesh diff',
                            'data': {
                                'frame_id': frame_id,
                                'refine_poses': self.refine_poses,
                                'mesh_rms_m': float(np.sqrt(np.mean((_raw_mesh - _fin_mesh) ** 2))),
                                'pose_l2': float(np.linalg.norm(raw['body_pose'] - refined['body_pose'])),
                                'beta_same_as_raw': bool(np.allclose(raw['beta'], refined['beta'], atol=1e-5)),
                            },
                            'timestamp': int(time.time() * 1000),
                        }) + '\n')
                except Exception:
                    pass
            # #endregion

            if export_meshes and faces is not None:
                export_frame_mesh_from_npz(
                    out_path,
                    out_dir / f'{frame_id}_smplx.ply',
                    faces,
                )

        if export_meshes:
            from core.smplx_export import export_shared_rest_shape, shared_shape_path
            export_shared_rest_shape(
                shared_beta,
                self,
                shared_shape_path(prepared),
                faces,
            )

        return shared_beta

    def _finalize_sequence_raw(self, data_dir: str, frame_ids: List[str]) -> int:
        """Copy per-frame raw SMPLest-X outputs to smplx/{frame_id}_smplx.npz unchanged."""
        prepared = resolve_data_dir(data_dir)
        export_meshes = getattr(self, 'export_meshes', True)
        faces = None
        if export_meshes:
            from core.smplx_export import export_frame_mesh_from_npz, load_smplx_faces
            faces = load_smplx_faces(str(self.repo_root))

        written = 0
        for frame_id in frame_ids:
            raw_path = prepared / frame_id / 'smplx' / f'{frame_id}_smplx_raw.npz'
            if not raw_path.exists():
                continue

            data = np.load(raw_path, allow_pickle=True)
            record = {k: data[k] for k in data.files}
            record['source'] = np.array('smplest_x')

            out_dir = ensure_dir(prepared / frame_id / 'smplx')
            out_path = out_dir / f'{frame_id}_smplx.npz'
            np.savez(str(out_path), **record)

            # #region agent log
            if frame_id == frame_ids[0]:
                try:
                    import json, time
                    _log_path = Path(__file__).resolve().parent.parent.parent / 'FreeOrbit4D' / '.cursor' / 'debug-dbc40a.log'
                    with open(_log_path, 'a', encoding='utf-8') as _lf:
                        _lf.write(json.dumps({
                            'sessionId': 'dbc40a', 'runId': 'estimator', 'hypothesisId': 'H1',
                            'location': 'smplx_estimator.py:_finalize_sequence_raw',
                            'message': 'raw mode export frame0',
                            'data': {
                                'frame_id': frame_id,
                                'beta_same_as_raw': True,
                                'use_shared_beta': False,
                            },
                            'timestamp': int(time.time() * 1000),
                        }) + '\n')
                except Exception:
                    pass
            # #endregion

            if export_meshes and faces is not None:
                from core.smplx_export import export_frame_mesh_from_npz
                export_frame_mesh_from_npz(
                    out_path,
                    out_dir / f'{frame_id}_smplx.ply',
                    faces,
                )
            written += 1

        if written == 0:
            raise RuntimeError('No SMPL-X raw outputs found for raw export.')
        return written

    @staticmethod
    def _fitted_raw_frame_ids(prepared: Path, frame_ids: List[str]) -> List[str]:
        return [
            fid for fid in frame_ids
            if (prepared / fid / 'smplx' / f'{fid}_smplx_raw.npz').is_file()
        ]

    def process_all_frames(self,
                           data_dir: str,
                           num_frames: Optional[int] = None,
                           allow_partial_fits: bool = False):
        """Run SMPLest-X on all frames, enforce shared beta, and save per-frame outputs."""
        prepared = resolve_data_dir(data_dir)
        frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
        if not frame_ids:
            raise ValueError(f'No frames found in {prepared}')

        self.validate_setup(str(prepared), frame_ids=frame_ids)
        self.load_model()

        print('=' * 80)
        if self.use_shared_beta:
            print('Step 1.2a: SMPL-X estimation (SMPLest-X + shared beta)')
        else:
            print('Step 1.2a: SMPL-X estimation (SMPLest-X raw per-frame)')
        print('=' * 80)
        print(f'  Directory: {prepared}')
        print(f'  Frames: {len(frame_ids)}')
        print(f'  Bbox select: {self.bbox_select}')
        if self.bbox_select == 'mask_iou':
            print(f'  Bbox min mask IoU: {self.bbox_min_mask_iou}')
        print(f'  Shared beta: {self.use_shared_beta}')
        if self.use_shared_beta:
            print(f'  Shared beta method: {self.shared_beta_method}')
            print(f'  Pose refinement: {self.refine_poses}')
        print('=' * 80)

        success = 0
        for frame_id in tqdm(frame_ids, desc='SMPLest-X inference', unit='frame'):
            if self.process_frame(str(prepared), frame_id) is not None:
                success += 1

        print(f'  Raw inference: {success}/{len(frame_ids)} frames succeeded')
        if success == 0:
            raise RuntimeError('SMPLest-X inference failed for all frames.')
        if success < len(frame_ids):
            if allow_partial_fits:
                print(
                    f'  WARNING: partial sequence ({success}/{len(frame_ids)} frames). '
                    f'Continuing with fitted frames only.'
                )
            else:
                raise RuntimeError(
                    f'SMPLest-X inference succeeded on only {success}/{len(frame_ids)} frames. '
                    f'YOLO likely missed the subject on the remaining frames — check visibility, '
                    f'occlusion, and stage_1.smplx.detection_conf.'
                )

        fitted_ids = self._fitted_raw_frame_ids(prepared, frame_ids)
        if not fitted_ids:
            raise RuntimeError('No SMPL-X raw outputs were written.')

        if self.use_shared_beta:
            shared_beta = self.finalize_sequence(str(prepared), fitted_ids)
            print(f'  Shared beta: {np.array2string(shared_beta, precision=4)}')
            if getattr(self, 'export_meshes', True):
                from core.smplx_export import shared_shape_path
                print(f'  Shared rest-shape mesh: {shared_shape_path(prepared)}')
        else:
            n_written = self._finalize_sequence_raw(str(prepared), fitted_ids)
            print(f'  Raw per-frame exports: {n_written}/{len(frame_ids)} frame(s)')

        if getattr(self, 'export_meshes', True):
            print(f'  Per-frame pose meshes: {{frame_id}}/smplx/{{frame_id}}_smplx.ply')
        print('=' * 80)

    @classmethod
    def from_config(cls, config):
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)

        repo_root = resolve_repo_root(
            config.get(
                'stage_1.smplx.repo_root',
                Path(__file__).resolve().parent.parent / 'third_party' / 'SMPLest-X',
            )
        )

        estimator = cls(
            repo_root=str(repo_root),
            ckpt_name=config.get('stage_1.smplx.ckpt_name', 'smplest_x_h'),
            device=config.get('common.device', 'cuda'),
            detection_conf=config.get('stage_1.smplx.detection_conf', 0.5),
            bbox_select=config.get('stage_1.smplx.bbox_select', 'largest'),
            bbox_min_mask_iou=float(config.get('stage_1.smplx.bbox_min_mask_iou', 0.0)),
            bbox_tiebreak=config.get('stage_1.smplx.bbox_tiebreak', 'area'),
            shared_beta_method=config.get('stage_1.smplx.shared_beta_method', 'median'),
            use_shared_beta=config.get('stage_1.smplx.use_shared_beta', True),
            refine_poses=config.get('stage_1.smplx.refine_poses', True),
            pose_refine_steps=config.get('stage_1.smplx.pose_refine_steps', 30),
            pose_refine_lr=config.get('stage_1.smplx.pose_refine_lr', 1e-2),
        )
        estimator.export_meshes = config.get('stage_1.smplx.export_meshes', True)
        return estimator
