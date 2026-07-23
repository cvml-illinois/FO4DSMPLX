"""Tests for Stage 1A artifact helpers."""

import tempfile
import unittest
from pathlib import Path

from core.stage_1a_artifacts import (
    count_foreground_5_views,
    frame_has_multiview_prep_images,
    is_direct_stage0_preparation,
    is_human_only_minimal_preparation,
    is_human_smplx_pipeline,
    pipeline_step_groups,
    recommend_resume_from,
    recommend_smplx_resume_from,
    require_foreground_5_views,
    require_human_only_preparation,
    smplx_outputs_complete,
    smplx_proxy_is_dense,
)


class Stage1AArtifactsTest(unittest.TestCase):
    def _make_scene(self, root: Path, frame_ids):
        for fid in frame_ids:
            (root / fid / 'pointcloud').mkdir(parents=True, exist_ok=True)
            (root / fid / 'smplx').mkdir(parents=True, exist_ok=True)

    def test_recommend_foreground_when_5_views_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_scene(root, ['00000', '00001'])
            (root / '00001' / 'pointcloud' / '00001_foreground_5_views.npz').write_bytes(b'')
            self.assertEqual(recommend_resume_from(root, None, 'smplx'), 'foreground')
            self.assertEqual(recommend_resume_from(root, None, 'align'), 'foreground')

    def test_recommend_align_when_smplx_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_scene(root, ['00000'])
            pc = root / '00000' / 'pointcloud'
            sm = root / '00000' / 'smplx'
            (pc / '00000_foreground_5_views.npz').write_bytes(b'')
            (sm / '00000_smplx.npz').write_bytes(b'')
            self.assertEqual(recommend_resume_from(root, None, 'smplx'), 'align')
            self.assertTrue(smplx_outputs_complete(root, None))

    def test_require_foreground_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_scene(root, ['00000'])
            with self.assertRaises(FileNotFoundError):
                require_foreground_5_views(root, None)
            present, total, _ = count_foreground_5_views(root, None)
            self.assertEqual((present, total), (0, 1))

    def test_recommend_smplx_resume_honors_monocular_with_partial_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_scene(root, ['00000', '00001'])
            (root / '00000' / 'smplx' / '00000_smplx.npz').write_bytes(b'')
            self.assertEqual(
                recommend_smplx_resume_from(root, None, 'monocular'),
                'monocular',
            )

    def test_recommend_smplx_resume_needs_estimation_when_no_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_scene(root, ['00000'])
            self.assertEqual(recommend_smplx_resume_from(root, None, 'monocular'), 'smplx')

    def test_smplx_proxy_is_dense_recognizes_surface_samples(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'proxy.npz'
            np.savez(
                path,
                points=np.zeros((90475, 3), dtype=np.float32),
                source='smplx_world_dense',
                num_surface_samples=80000,
                surface_samples=80000,
            )
            self.assertTrue(smplx_proxy_is_dense(path, 80000))
            self.assertTrue(smplx_proxy_is_dense(path, 90000))  # source=smplx_world_dense

    def test_human_only_uses_direct_stage0_and_minimal_prep(self):
        from utils.config import Config

        cfg = Config('configs/scenes/run2.yaml')
        self.assertTrue(is_human_smplx_pipeline(cfg))
        self.assertTrue(is_direct_stage0_preparation(cfg))
        self.assertTrue(is_human_only_minimal_preparation(cfg))
        steps = pipeline_step_groups(cfg)
        self.assertEqual(steps['stage_0'], ['preparation'])
        self.assertNotIn('multiview', steps['all'])
        self.assertNotIn('foreground', steps['all'])

    def test_multiview_prep_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / '00000' / 'images'
            images.mkdir(parents=True)
            (images / '00000_0.png').write_bytes(b'')
            (images / '00000_original.png').write_bytes(b'')
            self.assertTrue(frame_has_multiview_prep_images(root, '00000'))
            with self.assertRaises(RuntimeError):
                require_human_only_preparation(root, None)


if __name__ == '__main__':
    unittest.main()
