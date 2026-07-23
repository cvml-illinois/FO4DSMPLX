"""FG/BG point split: mask-only (SAM/FG mask dilation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np


@dataclass
class FgBgSplitConfig:
    mode: str = 'mask_only'
    exclude_border: bool = True


def compute_padded_mask(foreground_mask: np.ndarray, pad_pixels: int) -> np.ndarray:
    """Morphologically dilate foreground mask."""
    if pad_pixels <= 0 or not np.any(foreground_mask):
        return foreground_mask.astype(bool).copy()

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (pad_pixels * 2 + 1, pad_pixels * 2 + 1),
    )
    padded_mask_uint8 = cv2.dilate(
        foreground_mask.astype(np.uint8) * 255,
        kernel,
        iterations=1,
    )
    return padded_mask_uint8 > 0


def world_points_to_camera_z(
    points_map: np.ndarray,
    extrinsic_3x4: np.ndarray,
) -> np.ndarray:
    """Map (H, W, 3) world points to per-pixel camera-space Z."""
    h, w, _ = points_map.shape
    flat = points_map.reshape(-1, 3)
    valid = np.isfinite(flat).all(axis=1) & (np.linalg.norm(flat, axis=1) > 1e-8)

    z_cam = np.full(h * w, np.nan, dtype=np.float32)
    if not valid.any():
        return z_cam.reshape(h, w)

    r = extrinsic_3x4[:3, :3]
    t = extrinsic_3x4[:3, 3]
    cam = (r @ flat[valid].T).T + t
    z_cam[valid] = cam[:, 2].astype(np.float32)
    return z_cam.reshape(h, w)


def split_fg_bg(
    mask_fg: np.ndarray,
    points_map: np.ndarray,
    extrinsic_3x4: np.ndarray,
    pad_pixels: int,
    conf_map: Optional[np.ndarray] = None,
    config: Optional[FgBgSplitConfig] = None,
) -> Dict[str, np.ndarray]:
    """Split pixels into FG/BG masks using the input foreground mask only."""
    config = config or FgBgSplitConfig()
    mode = str(config.mode).lower()
    if mode != 'mask_only':
        raise ValueError(
            f"fg_bg_split_mode={mode!r} is not supported in FO4DSMPLX. "
            "Use 'mask_only' only (fusion mode was removed)."
        )

    mask_fg = mask_fg.astype(bool)
    padded_mask = compute_padded_mask(mask_fg, pad_pixels)
    z_cam = world_points_to_camera_z(points_map, extrinsic_3x4)
    _ = conf_map  # unused in mask_only; kept for call-site compatibility

    fg_mask = mask_fg.copy()
    bg_mask = ~padded_mask if config.exclude_border else ~fg_mask

    return {
        'fg_mask': fg_mask,
        'bg_mask': bg_mask,
        'padded_mask': padded_mask,
        'fused_foreground_mask': fg_mask,
        'z_cam': z_cam,
    }
