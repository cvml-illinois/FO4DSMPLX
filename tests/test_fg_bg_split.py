"""Unit tests for mask-only FG/BG split."""

import numpy as np
import pytest

from core.fg_bg_split import FgBgSplitConfig, split_fg_bg, world_points_to_camera_z


def _make_synthetic_scene(h: int = 32, w: int = 48):
    yy, xx = np.mgrid[0:h, 0:w]
    mask_fg = (xx >= w // 3) & (xx < 2 * w // 3) & (yy >= h // 4) & (yy < 3 * h // 4)
    z_cam = np.full((h, w), 5.0, dtype=np.float32)
    z_cam[mask_fg] = 2.0
    points_map = np.zeros((h, w, 3), dtype=np.float32)
    points_map[..., 2] = z_cam
    extrinsic = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ], dtype=np.float32)
    return mask_fg, points_map, extrinsic, z_cam


def test_world_points_to_camera_z_identity():
    _, points_map, extrinsic, z_cam = _make_synthetic_scene()
    z_out = world_points_to_camera_z(points_map, extrinsic)
    np.testing.assert_allclose(z_out, z_cam, rtol=1e-5)


def test_mask_only_split_matches_legacy():
    mask_fg, points_map, extrinsic, _ = _make_synthetic_scene()
    split = split_fg_bg(
        mask_fg=mask_fg,
        points_map=points_map,
        extrinsic_3x4=extrinsic,
        pad_pixels=0,
        config=FgBgSplitConfig(mode='mask_only', exclude_border=False),
    )
    assert np.array_equal(split['fg_mask'], mask_fg)
    assert np.array_equal(split['bg_mask'], ~mask_fg)


def test_fusion_mode_raises():
    mask_fg, points_map, extrinsic, _ = _make_synthetic_scene()
    with pytest.raises(ValueError, match='mask_only'):
        split_fg_bg(
            mask_fg=mask_fg,
            points_map=points_map,
            extrinsic_3x4=extrinsic,
            pad_pixels=0,
            config=FgBgSplitConfig(mode='fusion'),
        )
