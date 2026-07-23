"""Unit tests for SMPLest-X raw (no shared beta) export path."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.smplx_estimator import SMPLestXEstimator


class TestSmplxEstimatorRaw(unittest.TestCase):
    def test_fitted_raw_frame_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            raw_dir = prepared / '00000' / 'smplx'
            raw_dir.mkdir(parents=True)
            (raw_dir / '00000_smplx_raw.npz').write_bytes(b'')
            ids = SMPLestXEstimator._fitted_raw_frame_ids(prepared, ['00000', '00001'])
            self.assertEqual(ids, ['00000'])

    def test_finalize_sequence_raw_preserves_beta(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            frame_id = '00000'
            smplx_dir = prepared / frame_id / 'smplx'
            smplx_dir.mkdir(parents=True)
            beta = np.arange(10, dtype=np.float32)
            raw = {
                'beta': beta,
                'root_pose': np.zeros(3, dtype=np.float32),
                'body_pose': np.zeros(63, dtype=np.float32),
                'lhand_pose': np.zeros(45, dtype=np.float32),
                'rhand_pose': np.zeros(45, dtype=np.float32),
                'jaw_pose': np.zeros(3, dtype=np.float32),
                'expression': np.zeros(10, dtype=np.float32),
                'cam_trans': np.zeros(3, dtype=np.float32),
                'joints_cam': np.zeros((55, 3), dtype=np.float32),
                'mesh_cam': np.zeros((100, 3), dtype=np.float32),
                'focal': np.array([500.0, 500.0], dtype=np.float32),
                'princpt': np.array([400.0, 240.0], dtype=np.float32),
                'image_size': np.array([480, 832], dtype=np.int32),
            }
            np.savez(smplx_dir / f'{frame_id}_smplx_raw.npz', **raw)

            estimator = SMPLestXEstimator(
                repo_root=str(PROJECT_ROOT / 'third_party' / 'SMPLest-X'),
                use_shared_beta=False,
            )
            estimator.export_meshes = False
            n = estimator._finalize_sequence_raw(str(prepared), [frame_id])
            self.assertEqual(n, 1)

            out = np.load(smplx_dir / f'{frame_id}_smplx.npz', allow_pickle=True)
            np.testing.assert_array_equal(out['beta'], beta)
            self.assertEqual(str(out['source']), 'smplest_x')


if __name__ == '__main__':
    unittest.main()
