"""SMPL-X integration tests (CPU-safe unless noted)."""

from __future__ import annotations

import sys
import os
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.smplx_paths import (
    find_frame_source_image,
    frame_image_candidates,
    resolve_data_dir,
    resolve_repo_root,
    validate_human_model_files,
)
from core.smplx_estimator import SMPLestXEstimator
from utils.config import Config


class TestSmplxPaths(unittest.TestCase):
    def test_resolve_repo_root(self):
        repo = resolve_repo_root(PROJECT_ROOT / 'third_party' / 'SMPLest-X')
        self.assertTrue((repo / 'main' / 'base.py').is_file())

    def test_find_frame_source_image_prefers_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            frame_id = '00000'
            img_dir = data_dir / frame_id / 'images'
            img_dir.mkdir(parents=True)
            original = img_dir / f'{frame_id}_original.png'
            foreground = img_dir / f'{frame_id}_foreground.png'
            original.write_bytes(b'png')
            foreground.write_bytes(b'png')
            found = find_frame_source_image(data_dir, frame_id)
            self.assertEqual(found, original.resolve())

    def test_find_frame_source_image_fallback_to_foreground(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            frame_id = '00001'
            img_dir = data_dir / frame_id / 'images'
            img_dir.mkdir(parents=True)
            foreground = img_dir / f'{frame_id}_foreground.png'
            foreground.write_bytes(b'png')
            found = find_frame_source_image(data_dir, frame_id)
            self.assertEqual(found, foreground.resolve())

    def test_find_frame_source_image_missing_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                find_frame_source_image(data_dir, '00000')

    def test_frame_image_candidates_include_root_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            frame_id = '00002'
            root_img = data_dir / frame_id / f'{frame_id}_original.png'
            root_img.parent.mkdir(parents=True)
            root_img.write_bytes(b'png')
            found = find_frame_source_image(data_dir, frame_id)
            self.assertEqual(found, root_img.resolve())

    @unittest.skipUnless(
        (PROJECT_ROOT / 'third_party' / 'SMPLest-X').is_dir(),
        'SMPLest-X vendor tree not present',
    )
    def test_validate_human_model_files(self):
        validate_human_model_files(PROJECT_ROOT / 'third_party' / 'SMPLest-X')


class TestSmplxEstimator(unittest.TestCase):
    @unittest.skipUnless(
        (PROJECT_ROOT / 'configs' / 'scenes' / 'breakdance.yaml').is_file(),
        'breakdance config missing',
    )
    def test_context_imports_with_generative_models_on_path(self):
        sys.path.append(str((PROJECT_ROOT / 'generative-models').resolve()))
        estimator = SMPLestXEstimator.from_config(Config('configs/scenes/breakdance.yaml'))
        with estimator._smplest_x_context():
            from main.base import Tester  # noqa: F401
            from human_models.human_models import SMPLX  # noqa: F401

    @unittest.skipUnless(
        (PROJECT_ROOT / 'outputs' / 'prepared' / 'breakdance').is_dir(),
        'breakdance prepared data missing',
    )
    def test_source_image_readable_after_chdir(self):
        estimator = SMPLestXEstimator.from_config(Config('configs/scenes/breakdance.yaml'))
        rel_data_dir = Path('outputs/prepared/breakdance')
        img_path = find_frame_source_image(resolve_data_dir(rel_data_dir), '00000')
        smplest_dir = PROJECT_ROOT / 'third_party' / 'SMPLest-X'
        previous = Path.cwd()
        os.chdir(smplest_dir)
        try:
            with estimator._smplest_x_context():
                from utils.data_utils import load_img
                img = load_img(str(img_path))
        finally:
            os.chdir(previous)
        self.assertEqual(len(img.shape), 3)


if __name__ == '__main__':
    unittest.main()
