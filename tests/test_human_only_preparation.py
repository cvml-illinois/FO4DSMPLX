"""Tests for human-only Stage 0 direct preparation."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.data_processor import DataProcessor


class HumanOnlyPreparationTest(unittest.TestCase):
    def _write_raw_pair(self, images_dir: Path, masks_dir: Path, stem: str):
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        img = np.full((100, 120, 3), 180, dtype=np.uint8)
        mask = np.zeros((100, 120), dtype=np.uint8)
        mask[20:80, 30:90] = 255
        Image.fromarray(img).save(images_dir / f'{stem}.png')
        cv2.imwrite(str(masks_dir / f'{stem}.png'), mask)

    def test_minimal_prep_writes_only_original_and_fg_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / 'images'
            masks_dir = root / 'masks'
            out_dir = root / 'prepared'
            self._write_raw_pair(images_dir, masks_dir, 'frame_a')

            processor = DataProcessor(
                output_height=48,
                output_width=80,
                human_only_minimal=True,
            )
            processor.process_scene_from_raw(
                images_dir=str(images_dir),
                masks_dir=str(masks_dir),
                output_dir=str(out_dir),
            )

            frame_dir = out_dir / '00000'
            images = sorted((frame_dir / 'images').glob('*.png'))
            masks = sorted((frame_dir / 'masks').glob('*.png'))
            self.assertEqual([p.name for p in images], ['00000_original.png'])
            self.assertEqual([p.name for p in masks], ['00000_foreground_mask.png'])


if __name__ == '__main__':
    unittest.main()
