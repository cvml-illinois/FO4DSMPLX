"""Per-frame YOLO bbox selection for SMPLest-X."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class BboxSelectionResult:
    index: int
    iou: float
    coverage: float
    mode: str
    fallback_used: bool
    fallback_reason: Optional[str] = None


def find_frame_foreground_mask(prepared: Path, frame_id: str) -> Optional[Path]:
    """Resolve foreground mask path with fallbacks."""
    candidates = [
        prepared / frame_id / 'masks' / f'{frame_id}_foreground_mask.png',
        prepared / frame_id / 'masks' / f'{frame_id}_original_mask.png',
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def bbox_mask_iou(bbox_xywh: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Return (IoU, coverage) for bbox vs binary mask."""
    x, y, w, h = bbox_xywh
    x1, y1 = int(floor(x)), int(floor(y))
    x2, y2 = int(ceil(x + w)), int(ceil(y + h))

    h_img, w_img = mask.shape[:2]
    x1 = max(0, min(x1, w_img))
    x2 = max(0, min(x2, w_img))
    y1 = max(0, min(y1, h_img))
    y2 = max(0, min(y2, h_img))

    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0

    roi = mask[y1:y2, x1:x2]
    intersection = float(roi.sum())
    if intersection == 0:
        return 0.0, 0.0

    bbox_area = (x2 - x1) * (y2 - y1)
    union = bbox_area + float(mask.sum()) - intersection
    iou = intersection / max(union, 1.0)
    coverage = intersection / max(bbox_area, 1.0)
    return iou, coverage


def load_frame_foreground_mask(prepared: Path, frame_id: str) -> Optional[np.ndarray]:
    """Load binary foreground mask for a prepared frame, if available."""
    mask_path = find_frame_foreground_mask(prepared, frame_id)
    if mask_path is None:
        return None
    raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None
    return raw >= 127


def _bbox_area_xyxy(box: np.ndarray) -> float:
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def _xyxy_to_xywh(box: np.ndarray) -> np.ndarray:
    return np.array(
        [box[0], box[1], box[2] - box[0], box[3] - box[1]],
        dtype=np.float64,
    )


def select_yolo_bbox(
    boxes_xyxy: np.ndarray,
    mask: Optional[np.ndarray],
    *,
    mode: str = 'largest',
    min_mask_iou: float = 0.0,
    tiebreak: str = 'area',
) -> Tuple[np.ndarray, BboxSelectionResult]:
    """Select one YOLO person bbox from ``boxes_xyxy`` (N, 4).

    Modes:
        largest: pick the largest-area bbox (legacy behavior).
        mask_iou: pick the bbox with highest mask IoU; fall back to largest when
            no mask is available or no bbox meets ``min_mask_iou``.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    if len(boxes) == 0:
        return boxes, BboxSelectionResult(
            index=-1,
            iou=0.0,
            coverage=0.0,
            mode=mode,
            fallback_used=False,
        )

    areas = np.array([_bbox_area_xyxy(box) for box in boxes], dtype=np.float64)
    largest_idx = int(np.argmax(areas))

    if mode == 'largest' or mask is None:
        reason = None
        if mode == 'mask_iou' and mask is None:
            reason = 'no foreground mask'
        return (
            boxes[largest_idx:largest_idx + 1],
            BboxSelectionResult(
                index=largest_idx,
                iou=0.0,
                coverage=0.0,
                mode='largest' if mode == 'largest' else mode,
                fallback_used=(mode == 'mask_iou'),
                fallback_reason=reason,
            ),
        )

    if mode != 'mask_iou':
        raise ValueError(f"Unknown bbox_select mode: {mode!r}")

    scores = []
    for box in boxes:
        iou, coverage = bbox_mask_iou(_xyxy_to_xywh(box), mask)
        scores.append((iou, coverage))

    eligible = [
        idx for idx, (iou, _) in enumerate(scores)
        if iou >= min_mask_iou
    ]

    if not eligible:
        return (
            boxes[largest_idx:largest_idx + 1],
            BboxSelectionResult(
                index=largest_idx,
                iou=scores[largest_idx][0],
                coverage=scores[largest_idx][1],
                mode=mode,
                fallback_used=True,
                fallback_reason='no bbox above min_mask_iou',
            ),
        )

    def sort_key(idx: int) -> Tuple[float, float]:
        iou, coverage = scores[idx]
        if tiebreak == 'coverage':
            return (iou, coverage)
        return (iou, areas[idx])

    best_idx = max(eligible, key=sort_key)
    iou, coverage = scores[best_idx]
    return (
        boxes[best_idx:best_idx + 1],
        BboxSelectionResult(
            index=best_idx,
            iou=float(iou),
            coverage=float(coverage),
            mode=mode,
            fallback_used=False,
        ),
    )
