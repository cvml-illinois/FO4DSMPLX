"""Camera encoding conversion utilities shared across reconstruction backends.

Convention (matches VGGT and VGGT-Omega):
  - OpenCV camera coordinates: x-right, y-down, z-forward
  - Extrinsics are camera-from-world (World2Cam): X_cam = R @ X_world + t
  - Pose encoding (9D absT_quaR_FoV): [T(3), quat(4), fov_h, fov_w]
  - Intrinsics assume principal point at image center (W/2, H/2)
  - First/reference frame defines the world coordinate origin
"""

from __future__ import annotations

from typing import Tuple

import torch


def pose_encoding_to_cameras(
    pose_enc: torch.Tensor,
    image_size_hw: Tuple[int, int],
    *,
    use_vggt_utils: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode 9D pose encoding to W2C extrinsics and pixel intrinsics.

    Args:
        pose_enc: [B, S, 9] absT_quaR_FoV encoding.
        image_size_hw: (H, W) at which intrinsics are defined.
        use_vggt_utils: If True, use vendored page-4d/vggt pose_enc (VGGT path).
            If False, use vggt_omega.utils.pose_enc.encoding_to_camera.

    Returns:
        extrinsics [B, S, 3, 4], intrinsics [B, S, 3, 3]
    """
    if use_vggt_utils:
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        return pose_encoding_to_extri_intri(pose_enc, image_size_hw)
    from vggt_omega.utils.pose_enc import encoding_to_camera
    return encoding_to_camera(pose_enc, image_size_hw)


def validate_camera_outputs(
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    depths: torch.Tensor,
    *,
    backend_name: str,
) -> None:
    """Sanity-check tensor ranks/shapes; fail loudly on mismatch."""
    B, S = extrinsics.shape[:2]
    H, W = depths.shape[-2:]
    if extrinsics.shape != (B, S, 3, 4):
        raise ValueError(f'{backend_name}: extrinsics shape {extrinsics.shape}, expected ({B},{S},3,4)')
    if intrinsics.shape != (B, S, 3, 3):
        raise ValueError(f'{backend_name}: intrinsics shape {intrinsics.shape}, expected ({B},{S},3,3)')
    if depths.shape != (B, S, H, W):
        raise ValueError(f'{backend_name}: depths shape {depths.shape}, expected ({B},{S},{H},{W})')
    if not torch.isfinite(extrinsics).all():
        raise ValueError(f'{backend_name}: extrinsics contain non-finite values')
    if not torch.isfinite(intrinsics).all():
        raise ValueError(f'{backend_name}: intrinsics contain non-finite values')
    if not torch.isfinite(depths).all():
        raise ValueError(f'{backend_name}: depths contain non-finite values')
