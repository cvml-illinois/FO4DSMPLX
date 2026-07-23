"""Normalized reconstruction output schema for FreeOrbit4D."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch


@dataclass
class PreprocessInfo:
    """Metadata from backend-specific image preprocessing."""

    padded_sizes: torch.Tensor       # [N, 2] (H, W) at inference resolution
    scaled_sizes: torch.Tensor         # [N, 2] (H, W) before padding
    original_sizes: torch.Tensor       # [N, 2] (H, W) source image size
    pad_coords: torch.Tensor           # [N, 4] (top, bottom, left, right)
    images_padded: torch.Tensor        # [N, 3, H, W] in [0, 1]
    masks_padded: Optional[torch.Tensor] = None  # [N, 1, H, W]


@dataclass
class ReconstructionOutput:
    """Normalized feed-forward reconstruction result at inference resolution."""

    extrinsics: torch.Tensor           # [B, S, 3, 4] OpenCV W2C (camera-from-world)
    intrinsics: torch.Tensor           # [B, S, 3, 3] at inference H,W; principal point at center
    depths: torch.Tensor               # [B, S, H, W]
    depth_confidences: torch.Tensor    # [B, S, H, W]
    pointmaps: Optional[torch.Tensor]  # [B, S, H, W, 3] world XYZ; None if not native
    point_confidences: Optional[torch.Tensor]  # [B, S, H, W]
    tracks: Optional[Any] = None       # Unused by FreeOrbit4D; always None today
    pose_enc: Optional[torch.Tensor] = None    # [B, S, 9] absT_quaR_FoV if available
    preprocess: Optional[PreprocessInfo] = None
    backend_name: str = ''
    pointmaps_source: str = 'native'   # 'native' | 'backproject'
    raw: dict = field(default_factory=dict)
