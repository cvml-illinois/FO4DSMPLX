"""Page-4D DPG monocular lifting backend (temporal scene reconstruction)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import torch

from core.reconstruction.backends.base import ReconstructionBackend
from core.reconstruction.camera import pose_encoding_to_cameras, validate_camera_outputs
from core.reconstruction.preprocess import preprocess_vggt
from core.reconstruction.schema import PreprocessInfo, ReconstructionOutput


class Page4dDpgBackend(ReconstructionBackend):
    """PAGE-4D DPG temporal monocular lifting (vggt_t_mask_mlp_fin10)."""

    name = 'page4d_dpg'

    def __init__(
        self,
        device: str = 'cuda',
        checkpoint: Optional[str] = None,
        target_long_edge: int = 518,
        divisor: int = 14,
        dtype: Optional[torch.dtype] = None,
    ):
        self.device = device
        self.checkpoint = checkpoint
        self.target_long_edge = target_long_edge
        self.divisor = divisor
        self.dtype = dtype
        self.model = None

    def _default_checkpoint(self) -> Path:
        return Path(__file__).resolve().parents[3] / 'checkpoints' / 'dpg' / 'checkpoint_150.pt'

    def _resolve_dtype(self) -> torch.dtype:
        if self.dtype is not None:
            return self.dtype
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            return torch.bfloat16 if capability[0] >= 8 else torch.float16
        return torch.float32

    def load(self) -> None:
        page_4d_path = Path(__file__).resolve().parents[3] / 'page-4d'
        if str(page_4d_path) not in sys.path:
            sys.path.insert(0, str(page_4d_path))

        from vggt_t_mask_mlp_fin10.models.vggt import VGGT as DPG

        ckpt_path = Path(self.checkpoint) if self.checkpoint else self._default_checkpoint()
        if not ckpt_path.exists():
            raise FileNotFoundError(f'DPG weight file not found: {ckpt_path}')

        print('Loading Page-4D DPG monocular lifting backend...')
        self.dtype = self._resolve_dtype()
        self.model = DPG()
        map_location = self.device if torch.cuda.is_available() else 'cpu'
        self.model.load_state_dict(
            torch.load(str(ckpt_path), map_location=map_location, weights_only=False)['model'],
            strict=False,
        )
        self.model.to(self.device if torch.cuda.is_available() else 'cpu').eval()
        print(f'  checkpoint: {ckpt_path}')
        print('Page-4D DPG backend loaded.\n')

    def preprocess(self, image_paths: List[str], mask_paths: List[str]) -> PreprocessInfo:
        return preprocess_vggt(
            image_paths,
            mask_paths,
            target_long_edge=self.target_long_edge,
            divisor=self.divisor,
        )

    def infer(self, preprocess: PreprocessInfo) -> ReconstructionOutput:
        if self.model is None:
            self.load()

        images = preprocess.images_padded.to(self.device).unsqueeze(0)
        h, w = images.shape[-2:]

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=self.dtype, enabled=self.device != 'cpu'):
                aggregated_tokens_list, ps_idx = self.model.aggregator(images)
                pose_enc = self.model.camera_head(aggregated_tokens_list)[-1]
                extrinsics, intrinsics = pose_encoding_to_cameras(
                    pose_enc, (h, w), use_vggt_utils=True
                )

            with torch.amp.autocast('cuda', enabled=False):
                depth_map, depth_conf = self.model.depth_head(
                    aggregated_tokens_list, images, ps_idx
                )
                point_map, point_conf = self.model.point_head(
                    aggregated_tokens_list, images, ps_idx
                )

        depths = depth_map.squeeze(-1)
        if depth_conf.dim() == 5:
            depth_conf = depth_conf.squeeze(-1)
        pointmaps = point_map
        point_conf = point_conf.squeeze(-1) if point_conf.dim() == 5 else point_conf

        validate_camera_outputs(extrinsics, intrinsics, depths, backend_name=self.name)

        return ReconstructionOutput(
            pose_enc=pose_enc,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            depths=depths,
            depth_confidences=depth_conf,
            pointmaps=pointmaps,
            point_confidences=point_conf,
            tracks=None,
            preprocess=preprocess,
            backend_name=self.name,
            pointmaps_source='native',
            raw={
                'aggregated_tokens_list': aggregated_tokens_list,
                'ps_idx': ps_idx,
            },
        )

    def unload(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
