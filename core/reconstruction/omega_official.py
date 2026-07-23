"""Official VGGT-Omega scene reconstruction helpers.

Mirrors filtering from the upstream demo (visual_util.predictions_to_glb):
https://github.com/facebookresearch/vggt-omega
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class OmegaOfficialFilterConfig:
    """Point-cloud filtering aligned with the official VGGT-Omega demo."""

    conf_percentile: float = 20.0
    filter_depth_edges: bool = True
    depth_edge_rtol: float = 0.03
    mask_sky: bool = False
    mask_black_bg: bool = False
    mask_white_bg: bool = False
    max_scene_points: int = 0


def depth_edge(
    depth: np.ndarray,
    rtol: float = 0.03,
    kernel_size: int = 3,
) -> np.ndarray:
    """True where local relative depth jump exceeds rtol (official visual_util)."""
    depth = np.asarray(depth, dtype=np.float64)
    original_shape = depth.shape
    depth = depth.reshape(-1, *original_shape[-2:])

    pad = kernel_size // 2
    padded = np.pad(depth, ((0, 0), (pad, pad), (pad, pad)), mode='edge')
    depth_max = np.full_like(depth, -np.inf)
    depth_min = np.full_like(depth, np.inf)

    for y in range(kernel_size):
        for x in range(kernel_size):
            window = padded[:, y: y + depth.shape[-2], x: x + depth.shape[-1]]
            depth_max = np.maximum(depth_max, window)
            depth_min = np.minimum(depth_min, window)

    relative_jump = (depth_max - depth_min) / np.maximum(np.abs(depth), 1e-6)
    return (relative_jump > rtol).reshape(original_shape)


def apply_depth_edge_to_confidence(
    depth: np.ndarray,
    conf: np.ndarray,
    *,
    rtol: float = 0.03,
) -> np.ndarray:
    """Zero confidence at depth discontinuities (official demo behaviour)."""
    conf = np.asarray(conf, dtype=np.float64).copy()
    depth_2d = np.asarray(depth)
    if depth_2d.ndim == 4 and depth_2d.shape[-1] == 1:
        depth_2d = depth_2d[..., 0]
    if depth_2d.ndim == 3:
        edges = depth_edge(depth_2d, rtol=rtol)
        conf[edges] = 0.0
    elif depth_2d.ndim == 2:
        conf[depth_edge(depth_2d, rtol=rtol)] = 0.0
    return conf.astype(np.float32)


def build_scene_valid_mask(
    vertices: np.ndarray,
    conf: np.ndarray,
    colors: Optional[np.ndarray],
    config: OmegaOfficialFilterConfig,
    *,
    sky_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-point validity mask using official demo rules."""
    conf_pct = max(2.0, float(config.conf_percentile))
    vertices = np.asarray(vertices)
    conf = np.asarray(conf, dtype=np.float64).reshape(-1)
    mask = np.isfinite(vertices).all(axis=-1) & np.isfinite(conf)

    if conf_pct > 0 and np.any(mask):
        threshold = np.percentile(conf[mask], conf_pct)
        mask &= conf >= threshold
    mask &= conf > 1e-5

    if sky_mask is not None:
        mask &= np.asarray(sky_mask).reshape(-1) > 0.1

    if colors is not None and colors.size:
        colors_u8 = _colors_to_uint8(colors).reshape(-1, 3)
        if config.mask_black_bg:
            mask &= colors_u8.sum(axis=1) >= 16
        if config.mask_white_bg:
            mask &= ~(
                (colors_u8[:, 0] > 240)
                & (colors_u8[:, 1] > 240)
                & (colors_u8[:, 2] > 240)
            )

    return mask


def filter_scene_arrays(
    vertices: np.ndarray,
    colors: np.ndarray,
    conf: np.ndarray,
    config: OmegaOfficialFilterConfig,
    *,
    sky_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter flattened scene arrays; optionally subsample to max_scene_points."""
    mask = build_scene_valid_mask(vertices, conf, colors, config, sky_mask=sky_mask)
    vertices = vertices[mask]
    colors = colors[mask]
    conf = conf[mask]

    max_pts = int(config.max_scene_points)
    if max_pts > 0 and len(vertices) > max_pts:
        idx = np.linspace(0, len(vertices) - 1, max_pts).astype(np.int64)
        vertices = vertices[idx]
        colors = colors[idx]
        conf = conf[idx]

    return vertices, colors, conf


def _colors_to_uint8(colors: np.ndarray) -> np.ndarray:
    colors = np.asarray(colors)
    if colors.max() <= 1.0:
        colors = (colors * 255.0).clip(0, 255)
    return colors.astype(np.uint8)
