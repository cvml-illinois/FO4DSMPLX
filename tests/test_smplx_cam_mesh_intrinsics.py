"""Tests for SMPL-X camera-space mesh preview intrinsics selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.smplx_cam_mesh_video import (
    intrinsics_for_gt_focal_mesh,
    projection_intrinsics_for_smplx_fit,
)


class TestSmplxCamMeshIntrinsics(unittest.TestCase):
    def test_smplest_uses_npz_intrinsics(self):
        focal = np.array([1234.0, 1235.0], dtype=np.float32)
        princpt = np.array([400.0, 240.0], dtype=np.float32)
        smplx = {
            'source': np.array('smplest_x'),
            'focal': focal,
            'princpt': princpt,
            'image_size': np.array([480, 832], dtype=np.int32),
        }
        out_f, out_p = projection_intrinsics_for_smplx_fit(smplx)
        np.testing.assert_allclose(out_f, focal)
        np.testing.assert_allclose(out_p, princpt)

    def test_whac_uses_gt_focal(self):
        smplx = {
            'source': np.array('whac'),
            'focal': np.array([999.0, 999.0], dtype=np.float32),
            'princpt': np.array([1.0, 2.0], dtype=np.float32),
            'image_size': np.array([480, 832], dtype=np.int32),
        }
        out_f, out_p = projection_intrinsics_for_smplx_fit(smplx)
        exp_f, exp_p = intrinsics_for_gt_focal_mesh((480, 832))
        np.testing.assert_allclose(out_f, exp_f)
        np.testing.assert_allclose(out_p, exp_p)


if __name__ == '__main__':
    unittest.main()
