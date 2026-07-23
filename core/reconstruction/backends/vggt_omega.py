"""VGGT-Omega reconstruction backend."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import torch

from core.reconstruction.backends.base import ReconstructionBackend
from core.reconstruction.camera import pose_encoding_to_cameras, validate_camera_outputs
from core.reconstruction.preprocess import preprocess_vggt_omega, preprocess_vggt_omega_native
from core.reconstruction.schema import PreprocessInfo, ReconstructionOutput

_OMEGA_INSTALL_HINT = (
    'VGGT-Omega Python package is not installed.\n'
    'Install it with:\n'
    '  pip install git+https://github.com/facebookresearch/vggt-omega.git\n'
    'Download a checkpoint with:\n'
    '  bash download_checkpoints.sh vggt_omega\n'
    'Or set stage_1.foreground.vggt_omega.checkpoint to an existing .pt path.'
)


class VGGTOmegaBackend(ReconstructionBackend):
    """VGGT-Omega inference backend (cameras + depth; point maps derived downstream)."""

    name = 'vggt_omega'

    def __init__(
        self,
        device: str = 'cuda',
        checkpoint: Optional[str] = None,
        variant: str = '1B-512',
        image_resolution: int = 512,
        preprocess_mode: str = 'aspect_ratio',  # aspect_ratio | balanced | max_size
        patch_size: int = 16,
        enable_alignment: bool = False,
        dtype: Optional[torch.dtype] = None,
    ):
        self.device = device
        self.checkpoint = checkpoint
        self.variant = variant
        self.image_resolution = image_resolution
        self.preprocess_mode = preprocess_mode
        self.patch_size = patch_size
        self.enable_alignment = enable_alignment
        self.dtype = dtype
        self.model = None

    def _default_checkpoint(self) -> Path:
        root = Path(__file__).resolve().parents[3]
        if self.variant == '1B-256-text':
            return root / 'checkpoints' / 'vggt_omega' / 'vggt_omega_1b_256_text.pt'
        return root / 'checkpoints' / 'vggt_omega' / 'vggt_omega_1b_512.pt'

    def _resolve_dtype(self) -> torch.dtype:
        if self.dtype is not None:
            return self.dtype
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            return torch.bfloat16 if capability[0] >= 8 else torch.float16
        return torch.float32

    def _import_omega(self):
        try:
            from vggt_omega.models import VGGTOmega
            return VGGTOmega
        except ImportError as exc:
            raise ImportError(_OMEGA_INSTALL_HINT) from exc

    def load(self) -> None:
        VGGTOmega = self._import_omega()
        ckpt_path = Path(self.checkpoint) if self.checkpoint else self._default_checkpoint()

        if self.variant == '1B-256-text':
            enable_alignment = True
        else:
            enable_alignment = self.enable_alignment

        print(f'Loading VGGT-Omega backend ({self.variant})...')
        self.dtype = self._resolve_dtype()
        self.model = VGGTOmega(
            patch_size=self.patch_size,
            enable_alignment=enable_alignment,
        )

        if ckpt_path.exists():
            state = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
            if isinstance(state, dict) and 'model' in state:
                state = state['model']
            self.model.load_state_dict(state, strict=False)
            print(f'  checkpoint: {ckpt_path}')
        elif self.checkpoint and str(self.checkpoint).startswith('facebook/'):
            raise FileNotFoundError(
                f'VGGT-Omega HF checkpoint loading is not wired yet: {self.checkpoint}\n'
                f'Download locally to {self._default_checkpoint()} instead.'
            )
        else:
            raise FileNotFoundError(
                f'VGGT-Omega checkpoint not found: {ckpt_path}\n{_OMEGA_INSTALL_HINT}'
            )

        self.model.to(self.device).eval()
        print('VGGT-Omega backend loaded.\n')

    def preprocess(self, image_paths: List[str], mask_paths: List[str]) -> PreprocessInfo:
        if self.preprocess_mode == 'aspect_ratio':
            return preprocess_vggt_omega(
                image_paths,
                mask_paths,
                target_long_edge=self.image_resolution,
                divisor=self.patch_size,
            )
        return preprocess_vggt_omega_native(
            image_paths,
            mask_paths,
            image_resolution=self.image_resolution,
            mode=self.preprocess_mode,
            patch_size=self.patch_size,
        )

    def infer(self, preprocess: PreprocessInfo) -> ReconstructionOutput:
        if self.model is None:
            self.load()

        images = preprocess.images_padded.to(self.device).unsqueeze(0)
        h, w = images.shape[-2:]

        with torch.inference_mode():
            with torch.amp.autocast('cuda', dtype=self.dtype, enabled=self.device != 'cpu'):
                predictions = self.model(images)

        pose_enc = predictions['pose_enc']
        extrinsics, intrinsics = pose_encoding_to_cameras(
            pose_enc, (h, w), use_vggt_utils=False
        )

        depth = predictions['depth']
        depth_conf = predictions['depth_conf']

        if depth.dim() == 5 and depth.shape[-1] == 1:
            depth = depth.squeeze(-1)
        if depth.dim() == 4 and depth.shape[0] != 1:
            depth = depth.unsqueeze(0)
        elif depth.dim() == 3:
            depth = depth.unsqueeze(0)

        if depth_conf.dim() == 5:
            depth_conf = depth_conf.squeeze(-1)
        if depth_conf.dim() == 3:
            depth_conf = depth_conf.unsqueeze(0)

        validate_camera_outputs(extrinsics, intrinsics, depth, backend_name=self.name)

        return ReconstructionOutput(
            pose_enc=pose_enc,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            depths=depth,
            depth_confidences=depth_conf,
            pointmaps=None,
            point_confidences=None,
            tracks=None,
            preprocess=preprocess,
            backend_name=self.name,
            pointmaps_source='backproject',
            raw=dict(predictions),
        )

    def supports_tracks(self) -> bool:
        return False

    def unload(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
