"""Tests for SMPL-X mesh export."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.smplx_export import (
    export_frame_mesh_from_npz,
    frame_mesh_path,
    shared_shape_path,
    write_mesh_ply,
    zero_pose_smplx_params,
)


class SmplxExportTest(unittest.TestCase):
    def test_write_and_export_frame_mesh(self):
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame_id = '00000'
            smplx_dir = root / frame_id / 'smplx'
            smplx_dir.mkdir(parents=True)
            npz_path = smplx_dir / f'{frame_id}_smplx.npz'
            ply_path = frame_mesh_path(root, frame_id)
            np.savez(npz_path, mesh_cam=vertices)

            export_frame_mesh_from_npz(npz_path, ply_path, faces)
            self.assertTrue(ply_path.is_file())
            self.assertGreater(ply_path.stat().st_size, 0)

    def test_zero_pose_param_shapes(self):
        z = zero_pose_smplx_params()
        self.assertEqual(z['body_pose'].shape, (63,))
        self.assertEqual(z['lhand_pose'].shape, (45,))

    def test_shared_shape_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = shared_shape_path(root)
            self.assertEqual(path.name, 'shared_shape_rest.ply')
            self.assertEqual(path.parent.name, 'smplx')

    def test_write_mesh_ply_creates_parent_dirs(self):
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        vertices = np.zeros((3, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'nested' / 'mesh.ply'
            write_mesh_ply(vertices, faces, out)
            self.assertTrue(out.is_file())


if __name__ == '__main__':
    unittest.main()
