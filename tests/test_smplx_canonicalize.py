"""Unit tests for SMPL-X mesh canonicalization (pelvis center + root-rot removal)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.smplx_canonicalize import (
    axis_angle_to_rotmat,
    canonicalize_mesh_and_joints,
)
from core.smplx_canon_mesh_video import canon_mesh_to_view_camera
from core.smplx_align_source import (
    resolve_effective_align_source,
    resolve_joints_cam_for_alignment,
    resolve_mesh_for_alignment,
)


class TestSmplxCanonicalize(unittest.TestCase):
    def test_pelvis_centered_and_root_removed(self):
        rng = np.random.default_rng(0)
        # Synthetic posed mesh/joints in camera space.
        joints = rng.normal(size=(55, 3)).astype(np.float64)
        joints[0] = np.array([1.5, -0.2, 4.0])  # pelvis
        mesh = rng.normal(size=(200, 3)).astype(np.float64) + joints[0]
        root_aa = np.array([0.3, -0.5, 1.1], dtype=np.float64)
        R = axis_angle_to_rotmat(root_aa)

        mesh_c, joints_c, meta = canonicalize_mesh_and_joints(
            mesh, joints, root_aa, remove_root_rot=True
        )
        np.testing.assert_allclose(joints_c[0], np.zeros(3), atol=1e-6)
        np.testing.assert_allclose(meta['pelvis_cam'], joints[0], atol=1e-6)

        # Applying R_root to canon recovers centered (pre-derotation) points.
        recovered = mesh_c.astype(np.float64) @ R.T
        centered = mesh - joints[0]
        np.testing.assert_allclose(recovered, centered, atol=1e-5)

    def test_keep_root_rot_only_centers(self):
        joints = np.zeros((55, 3), dtype=np.float64)
        joints[0] = [2.0, 1.0, 3.0]
        joints[1] = [2.1, 1.0, 3.0]
        mesh = np.array([[2.0, 1.0, 3.0], [2.5, 0.5, 3.2]], dtype=np.float64)
        root_aa = np.array([0.0, 0.0, np.pi / 2], dtype=np.float64)

        mesh_c, joints_c, meta = canonicalize_mesh_and_joints(
            mesh, joints, root_aa, remove_root_rot=False
        )
        self.assertFalse(bool(meta['remove_root_rot']))
        np.testing.assert_allclose(joints_c[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(mesh_c[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(mesh_c[1], mesh[1] - joints[0], atol=1e-6)

    def test_align_source_canon_resolvers(self):
        mesh_cam = np.ones((10, 3), dtype=np.float32)
        mesh_canon = np.arange(30, dtype=np.float32).reshape(10, 3)
        joints_cam = np.zeros((55, 3), dtype=np.float32)
        joints_canon = np.arange(165, dtype=np.float32).reshape(55, 3)
        smplx = {
            'source': np.array('smplest_x'),
            'mesh_cam': mesh_cam,
            'joints_cam': joints_cam,
            'mesh_canon': mesh_canon,
            'joints_canon': joints_canon,
        }
        self.assertEqual(resolve_effective_align_source(smplx, 'canon'), 'canon')
        np.testing.assert_array_equal(
            resolve_mesh_for_alignment(smplx, 'canon'), mesh_canon.astype(np.float64)
        )
        np.testing.assert_array_equal(
            resolve_joints_cam_for_alignment(smplx, np.eye(55, 10), 'canon'),
            joints_canon,
        )

    def test_view_camera_places_mesh_in_front(self):
        mesh = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.2, 0.5, -0.1],
                [-0.2, -0.4, 0.1],
            ],
            dtype=np.float32,
        )
        mesh_view, focal, princpt = canon_mesh_to_view_camera(mesh, (480, 832))
        self.assertTrue(np.all(mesh_view[:, 2] > 0))
        self.assertEqual(focal.shape, (2,))
        np.testing.assert_allclose(princpt, [416.0, 240.0])
        # WRR path remaps Y-up/-Z to OpenCV (y and z negate).
        np.testing.assert_allclose(
            mesh_view[:, :2],
            np.stack([mesh[:, 0], -mesh[:, 1]], axis=1),
            atol=1e-5,
        )

    def test_view_camera_keeps_camspace_when_no_root_rot_removal(self):
        # Pelvis-centered OpenCV mesh: head above pelvis → negative Y.
        mesh = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, -0.5, 0.1],   # head
                [0.0, 0.6, 0.05],   # foot
            ],
            dtype=np.float32,
        )
        mesh_view, _, _ = canon_mesh_to_view_camera(
            mesh, (480, 832), remove_root_rot=False
        )
        self.assertTrue(np.all(mesh_view[:, 2] > 0))
        # Must not flip Y/Z — that made no-WRR previews upside-down / backwards.
        np.testing.assert_allclose(mesh_view[:, 0], mesh[:, 0], atol=1e-5)
        np.testing.assert_allclose(mesh_view[:, 1], mesh[:, 1], atol=1e-5)
        np.testing.assert_allclose(
            mesh_view[:, 2] - mesh_view[0, 2], mesh[:, 2], atol=1e-5
        )


if __name__ == '__main__':
    unittest.main()
