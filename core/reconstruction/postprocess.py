"""Resize reconstruction outputs back to original image space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from core.reconstruction.schema import PreprocessInfo, ReconstructionOutput
from utils.camera import intrinsics_padded_to_original
from utils.depth import backproject_depth_to_points_batch


@dataclass
class ResizedReconstruction:
    """Reconstruction tensors at original image resolution."""

    extrinsics: torch.Tensor           # [S, 3, 4]
    intrinsics: torch.Tensor           # [S, 3, 3]
    depths: torch.Tensor               # [S, H_orig, W_orig]
    depth_confidences: torch.Tensor  # [S, H_orig, W_orig]
    pointmaps: torch.Tensor            # [S, H_orig, W_orig, 3]
    point_confidences: torch.Tensor  # [S, H_orig, W_orig]
    original_size: Tuple[int, int]     # (H_orig, W_orig)
    pointmaps_source: str


def _native_pointmaps_usable(pm: torch.Tensor) -> bool:
    """True when pm is [S, H, W, 3] or [S, 3, H, W] with a non-empty XYZ channel."""
    if pm.dim() != 4:
        return False
    if pm.shape[-1] == 3:
        return True
    if pm.shape[1] == 3:
        return True
    return False


def _to_pointmaps_nchw(pm: torch.Tensor) -> torch.Tensor:
    """Convert per-sequence pointmaps to [S, 3, H, W] for resize."""
    if pm.shape[-1] == 3:
        return pm.permute(0, 3, 1, 2)
    if pm.shape[1] == 3:
        return pm
    raise ValueError(f'Unsupported native pointmap layout: {tuple(pm.shape)}')


def _crop_and_resize_maps(
    tensor: torch.Tensor,
    pad_top: int,
    pad_left: int,
    h_scaled: int,
    w_scaled: int,
    h_orig: int,
    w_orig: int,
    *,
    is_pointmap: bool = False,
) -> torch.Tensor:
    """Crop padding then bilinear resize to original size."""
    if is_pointmap:
        # [S, 3, H_pad, W_pad] — crop spatial dims, not the channel axis
        cropped = tensor[
            :, :, pad_top:pad_top + h_scaled, pad_left:pad_left + w_scaled
        ]
        resized = F.interpolate(cropped, size=(h_orig, w_orig), mode='bilinear', align_corners=False)
        return resized.permute(0, 2, 3, 1)
    cropped = tensor[:, pad_top:pad_top + h_scaled, pad_left:pad_left + w_scaled]
    if cropped.dim() == 3:
        cropped = cropped.unsqueeze(1)
    resized = F.interpolate(cropped, size=(h_orig, w_orig), mode='bilinear', align_corners=False)
    return resized.squeeze(1)


def resize_reconstruction_to_original(
    output: ReconstructionOutput,
    preprocess: PreprocessInfo,
    *,
    derive_pointmaps_if_missing: bool = True,
) -> ResizedReconstruction:
    """Crop padding, resize to source resolution, optionally derive point maps."""
    pad_top, _, pad_left, _ = preprocess.pad_coords[0].tolist()
    h_scaled, w_scaled = preprocess.scaled_sizes[0].tolist()
    h_orig, w_orig = preprocess.original_sizes[0].tolist()

    S = output.extrinsics.shape[1]
    extrinsics = output.extrinsics[0]
    intrinsics_padded = output.intrinsics[0]

    depths = output.depths[0]
    if depths.dim() == 4 and depths.shape[-1] == 1:
        depths = depths.squeeze(-1)
    depth_conf = output.depth_confidences[0]
    if depth_conf.dim() == 4 and depth_conf.shape[-1] == 1:
        depth_conf = depth_conf.squeeze(-1)

    depths_orig = _crop_and_resize_maps(
        depths, pad_top, pad_left, h_scaled, w_scaled, h_orig, w_orig
    )
    depth_conf_orig = _crop_and_resize_maps(
        depth_conf, pad_top, pad_left, h_scaled, w_scaled, h_orig, w_orig
    )

    pointmaps_source = output.pointmaps_source
    use_native = (
        output.pointmaps is not None
        and _native_pointmaps_usable(output.pointmaps[0])
    )

    if use_native:
        pm = _to_pointmaps_nchw(output.pointmaps[0])
        pointmaps_orig = _crop_and_resize_maps(
            pm, pad_top, pad_left, h_scaled, w_scaled, h_orig, w_orig, is_pointmap=True
        )
        if output.point_confidences is not None:
            pc = output.point_confidences[0]
            if pc.dim() == 4:
                pc = pc.squeeze(-1)
            point_conf_orig = _crop_and_resize_maps(
                pc, pad_top, pad_left, h_scaled, w_scaled, h_orig, w_orig
            )
        else:
            point_conf_orig = depth_conf_orig
    elif derive_pointmaps_if_missing:
        intrinsics_for_bp = intrinsics_padded_to_original(
            intrinsics_padded.unsqueeze(0),
            pad_top=pad_top,
            pad_left=pad_left,
            scaled_size=(h_scaled, w_scaled),
            original_size=(h_orig, w_orig),
        )[0]
        world_flat = backproject_depth_to_points_batch(
            depths_orig, intrinsics_for_bp, extrinsics
        )
        pointmaps_orig = world_flat.reshape(S, h_orig, w_orig, 3)
        point_conf_orig = depth_conf_orig
        pointmaps_source = 'backproject'
    else:
        shape = tuple(output.pointmaps[0].shape) if output.pointmaps is not None else None
        raise ValueError(
            f'Backend {output.backend_name} did not provide usable point maps '
            f'(shape={shape}) and derive_pointmaps_if_missing=False.'
        )

    intrinsics_orig = intrinsics_padded_to_original(
        intrinsics_padded.unsqueeze(0),
        pad_top=pad_top,
        pad_left=pad_left,
        scaled_size=(h_scaled, w_scaled),
        original_size=(h_orig, w_orig),
    )[0]

    _validate_pointmap_layout(pointmaps_orig, h_orig, w_orig, output.backend_name)

    return ResizedReconstruction(
        extrinsics=extrinsics,
        intrinsics=intrinsics_orig,
        depths=depths_orig,
        depth_confidences=depth_conf_orig,
        pointmaps=pointmaps_orig,
        point_confidences=point_conf_orig,
        original_size=(h_orig, w_orig),
        pointmaps_source=pointmaps_source,
    )


def _validate_pointmap_layout(
    pointmaps: torch.Tensor,
    h_orig: int,
    w_orig: int,
    backend_name: str,
) -> None:
    if pointmaps.dim() != 4 or pointmaps.shape[-1] != 3:
        raise ValueError(
            f'{backend_name}: pointmaps must be [S, H, W, 3], got {tuple(pointmaps.shape)}'
        )
    if pointmaps.shape[1] != h_orig or pointmaps.shape[2] != w_orig:
        raise ValueError(
            f'{backend_name}: pointmaps spatial size {(pointmaps.shape[1], pointmaps.shape[2])} '
            f'does not match original ({h_orig}, {w_orig})'
        )
