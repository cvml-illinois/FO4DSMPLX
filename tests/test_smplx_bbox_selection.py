"""Unit tests for per-frame SMPLest-X bbox selection."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.smplx_bbox_selection import load_frame_foreground_mask, select_yolo_bbox


def _center_dancer_mask(h: int = 480, w: int = 832) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 3, 2 * w // 3
    mask[y0:y1, x0:x1] = 255
    return mask >= 127


def _dancer_xyxy(h: int = 480, w: int = 832) -> np.ndarray:
    x0, x1 = w // 3, 2 * w // 3
    y0, y1 = h // 4, 3 * h // 4
    return np.array([[x0, y0, x1, y1]], dtype=np.float64)


def _audience_xyxy() -> np.ndarray:
    # Larger than dancer bbox but mostly outside the center mask.
    return np.array([[0.0, 100.0, 250.0, 420.0]], dtype=np.float64)


class TestSmplxBboxSelection(unittest.TestCase):
    def test_largest_mode_ignores_mask(self):
        mask = _center_dancer_mask()
        boxes = np.vstack([_audience_xyxy(), _dancer_xyxy()])
        selected, result = select_yolo_bbox(
            boxes,
            mask,
            mode='largest',
        )
        self.assertEqual(result.mode, 'largest')
        self.assertFalse(result.fallback_used)
        np.testing.assert_array_almost_equal(selected, _audience_xyxy())

    def test_mask_iou_picks_dancer_over_larger_audience(self):
        mask = _center_dancer_mask()
        boxes = np.vstack([_audience_xyxy(), _dancer_xyxy()])
        selected, result = select_yolo_bbox(
            boxes,
            mask,
            mode='mask_iou',
            min_mask_iou=0.01,
        )
        self.assertFalse(result.fallback_used)
        self.assertGreater(result.iou, 0.5)
        np.testing.assert_array_almost_equal(selected, _dancer_xyxy())

    def test_mask_iou_falls_back_without_mask(self):
        boxes = np.vstack([_audience_xyxy(), _dancer_xyxy()])
        selected, result = select_yolo_bbox(
            boxes,
            None,
            mode='mask_iou',
        )
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.fallback_reason, 'no foreground mask')
        np.testing.assert_array_almost_equal(selected, _audience_xyxy())

    def test_mask_iou_falls_back_when_no_bbox_meets_threshold(self):
        mask = _center_dancer_mask()
        boxes = _audience_xyxy()
        selected, result = select_yolo_bbox(
            boxes,
            mask,
            mode='mask_iou',
            min_mask_iou=0.5,
        )
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.fallback_reason, 'no bbox above min_mask_iou')
        np.testing.assert_array_almost_equal(selected, _audience_xyxy())

    def test_load_frame_foreground_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            frame_id = '00000'
            mask_dir = prepared / frame_id / 'masks'
            mask_dir.mkdir(parents=True)
            cv2.imwrite(
                str(mask_dir / f'{frame_id}_foreground_mask.png'),
                (_center_dancer_mask().astype(np.uint8) * 255),
            )
            mask = load_frame_foreground_mask(prepared, frame_id)
            self.assertIsNotNone(mask)
            self.assertTrue(mask.any())


if __name__ == '__main__':
    unittest.main()
