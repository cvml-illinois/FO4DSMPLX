"""Coordinate utilities for SMPL-X / FreeOrbit4D integration."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import json
import numpy as np

from core.smplx_paths import resolve_data_dir

# SMPLest-X 137-joint layout: key body anchors used for alignment.
BODY_JOINT_INDICES = np.array([
    0,   # Pelvis
    1, 2,  # L/R Hip
    3, 4,  # L/R Knee
    5, 6,  # L/R Ankle
    8, 9,  # L/R Shoulder
    10, 11,  # L/R Elbow
    12, 13,  # L/R Wrist
], dtype=np.int64)

# Standard SMPL-X J_regressor layout (55 joints; orig SMPL-X body ordering).
REGRESSOR_BODY_JOINT_INDICES = np.array([
    0,   # Pelvis
    1, 2,  # L_Hip, R_Hip
    4, 5,  # L_Knee, R_Knee  (skip Spine_1 at 3)
    7, 8,  # L_Ankle, R_Ankle (skip Spine_2 at 6)
    16, 17,  # L_Shoulder, R_Shoulder
    18, 19,  # L_Elbow, R_Elbow
    20, 21,  # L_Wrist, R_Wrist
], dtype=np.int64)

BODY_JOINT_NAMES = [
    'Pelvis', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle',
    'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist',
]

VITPOSE_COCO_17_NAMES = [
    'Nose',
    'L_Eye',
    'R_Eye',
    'L_Ear',
    'R_Ear',
    'L_Shoulder',
    'R_Shoulder',
    'L_Elbow',
    'R_Elbow',
    'L_Wrist',
    'R_Wrist',
    'L_Hip',
    'R_Hip',
    'L_Knee',
    'R_Knee',
    'L_Ankle',
    'R_Ankle',
]

VITPOSE_COCO_17_TO_BODY13 = {
    'L_Hip': 11,
    'R_Hip': 12,
    'L_Knee': 13,
    'R_Knee': 14,
    'L_Ankle': 15,
    'R_Ankle': 16,
    'L_Shoulder': 5,
    'R_Shoulder': 6,
    'L_Elbow': 7,
    'R_Elbow': 8,
    'L_Wrist': 9,
    'R_Wrist': 10,
}


def body_joint_indices_for_joints(joints_cam: np.ndarray) -> np.ndarray:
    """Pick body anchor indices matching the joint array layout."""
    n = int(len(joints_cam))
    if n >= 137:
        return BODY_JOINT_INDICES
    if n >= 55:
        return REGRESSOR_BODY_JOINT_INDICES
    raise ValueError(
        f'Unsupported joints_cam length {n} for alignment; expected >=55 (regressor) or >=137 (SMPLest-X)'
    )


def map_vitpose_coco17_to_body13(
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    *,
    score_threshold: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map COCO-17 body keypoints to the 13-joint SMPL-X alignment layout.

    Pelvis is synthesized from the midpoint of the left/right hip detections.
    """
    keypoints_xy = np.asarray(keypoints_xy, dtype=np.float64)
    keypoint_scores = np.asarray(keypoint_scores, dtype=np.float64).reshape(-1)
    if keypoints_xy.shape != (17, 2):
        raise ValueError(f'Expected keypoints_xy shape (17, 2), got {keypoints_xy.shape}')
    if keypoint_scores.shape != (17,):
        raise ValueError(f'Expected keypoint_scores shape (17,), got {keypoint_scores.shape}')

    mapped_xy = np.zeros((len(BODY_JOINT_NAMES), 2), dtype=np.float64)
    mapped_scores = np.zeros(len(BODY_JOINT_NAMES), dtype=np.float64)
    mapped_valid = np.zeros(len(BODY_JOINT_NAMES), dtype=bool)

    l_hip_idx = VITPOSE_COCO_17_TO_BODY13['L_Hip']
    r_hip_idx = VITPOSE_COCO_17_TO_BODY13['R_Hip']
    hips_finite = np.isfinite(keypoints_xy[[l_hip_idx, r_hip_idx]]).all(axis=1)
    hips_scored = keypoint_scores[[l_hip_idx, r_hip_idx]] >= float(score_threshold)
    if hips_finite.all() and hips_scored.all():
        mapped_xy[0] = 0.5 * (keypoints_xy[l_hip_idx] + keypoints_xy[r_hip_idx])
        mapped_scores[0] = float(np.minimum(
            keypoint_scores[l_hip_idx],
            keypoint_scores[r_hip_idx],
        ))
        mapped_valid[0] = True

    for body_offset, joint_name in enumerate(BODY_JOINT_NAMES[1:], start=1):
        coco_idx = VITPOSE_COCO_17_TO_BODY13[joint_name]
        mapped_xy[body_offset] = keypoints_xy[coco_idx]
        mapped_scores[body_offset] = keypoint_scores[coco_idx]
        mapped_valid[body_offset] = (
            np.isfinite(keypoints_xy[coco_idx]).all()
            and keypoint_scores[coco_idx] >= float(score_threshold)
        )

    return mapped_xy, mapped_scores, mapped_valid


def load_frame_camera(data_dir: str, frame_id: str) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Load W2C extrinsic (3x4), intrinsic (3x3), and image size for a frame."""
    camera_path = resolve_data_dir(data_dir) / 'global_camera.json'
    if not camera_path.exists():
        raise FileNotFoundError(f"Missing camera file: {camera_path}")

    with open(camera_path, 'r') as f:
        camera_data = json.load(f)

    if frame_id not in camera_data:
        raise KeyError(f"Frame {frame_id} not found in global_camera.json")

    frame_cam = camera_data[frame_id]
    extrinsic = np.array(frame_cam['extrinsic'], dtype=np.float64)
    intrinsic = np.array(frame_cam['intrinsic'], dtype=np.float64)
    image_size = tuple(camera_data.get('image_size', [480, 832]))
    return extrinsic, intrinsic, image_size


def cam_to_world(points_cam: np.ndarray, extrinsic_w2c: np.ndarray) -> np.ndarray:
    """Convert camera-space points to world/scene space (y-down, DPG convention)."""
    flat = points_cam.reshape(-1, 3)
    R = extrinsic_w2c[:3, :3]
    t = extrinsic_w2c[:3, 3]
    world = (R.T @ (flat - t).T).T
    return world.reshape(points_cam.shape)


def world_to_cam(points_world: np.ndarray, extrinsic_w2c: np.ndarray) -> np.ndarray:
    """Convert world/scene points to camera space."""
    flat = points_world.reshape(-1, 3)
    R = extrinsic_w2c[:3, :3]
    t = extrinsic_w2c[:3, 3]
    cam = (R @ flat.T).T + t
    return cam.reshape(points_world.shape)


def project_points(points_cam: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    """Project camera-space points to pixel coordinates (u, v)."""
    flat = points_cam.reshape(-1, 3)
    z = np.clip(flat[:, 2], 1e-6, None)
    u = intrinsic[0, 0] * flat[:, 0] / z + intrinsic[0, 2]
    v = intrinsic[1, 1] * flat[:, 1] / z + intrinsic[1, 2]
    return np.stack([u, v], axis=1)


def lookup_pointmap_at_pixels(pointmap: np.ndarray,
                              mask: np.ndarray,
                              pixels_uv: np.ndarray,
                              image_size: Tuple[int, int],
                              confidence: Optional[np.ndarray] = None
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample 3D points from a per-pixel pointmap at integer pixel locations.

    Returns:
        points: (N, 3) world points (zeros where invalid)
        valid: (N,) bool mask
        confidences: (N,) DPG confidence at sampled pixels (0 where invalid)
    """
    h, w = image_size
    points = []
    valid = []
    confidences = []

    for u, v in pixels_uv:
        ui = int(round(u))
        vi = int(round(v))
        if 0 <= ui < w and 0 <= vi < h and mask[vi, ui]:
            points.append(pointmap[vi, ui])
            valid.append(True)
            if confidence is not None:
                confidences.append(float(confidence[vi, ui]))
            else:
                confidences.append(1.0)
        else:
            points.append(np.zeros(3, dtype=np.float64))
            valid.append(False)
            confidences.append(0.0)

    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(valid, dtype=bool),
        np.asarray(confidences, dtype=np.float64),
    )


def lookup_pointmap_around_pixels(pointmap: np.ndarray,
                                  mask: np.ndarray,
                                  pixels_uv: np.ndarray,
                                  image_size: Tuple[int, int],
                                  confidence: Optional[np.ndarray] = None,
                                  *,
                                  window_radius: int = 4,
                                  min_window_samples: int = 1
                                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 3D points from a local FG window around each keypoint pixel.

    The returned point is a confidence- and distance-weighted average over valid
    foreground pixels in the local neighborhood.
    """
    h, w = image_size
    pointmap = np.asarray(pointmap, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    pixels_uv = np.asarray(pixels_uv, dtype=np.float64)
    confidence_map = None if confidence is None else np.asarray(confidence, dtype=np.float64)

    points = []
    valid = []
    confidences = []
    sample_counts = []
    radius = max(int(window_radius), 0)
    sigma = max(radius * 0.5, 1.0)

    for u, v in pixels_uv:
        if not np.isfinite([u, v]).all():
            points.append(np.zeros(3, dtype=np.float64))
            valid.append(False)
            confidences.append(0.0)
            sample_counts.append(0)
            continue

        ui = int(round(float(u)))
        vi = int(round(float(v)))
        if not (0 <= ui < w and 0 <= vi < h):
            points.append(np.zeros(3, dtype=np.float64))
            valid.append(False)
            confidences.append(0.0)
            sample_counts.append(0)
            continue

        x0 = max(0, ui - radius)
        x1 = min(w, ui + radius + 1)
        y0 = max(0, vi - radius)
        y1 = min(h, vi + radius + 1)
        local_mask = mask[y0:y1, x0:x1]
        ys, xs = np.nonzero(local_mask)
        if len(xs) < int(min_window_samples):
            points.append(np.zeros(3, dtype=np.float64))
            valid.append(False)
            confidences.append(0.0)
            sample_counts.append(int(len(xs)))
            continue

        xs_world = xs + x0
        ys_world = ys + y0
        dist2 = (xs_world.astype(np.float64) - float(u)) ** 2 + (ys_world.astype(np.float64) - float(v)) ** 2
        spatial_weights = np.exp(-0.5 * dist2 / (sigma ** 2))
        if confidence_map is not None:
            conf_values = np.clip(confidence_map[ys_world, xs_world], 1e-6, None)
        else:
            conf_values = np.ones(len(xs_world), dtype=np.float64)
        weights = spatial_weights * conf_values
        weights_sum = float(weights.sum())
        if weights_sum <= 1e-12:
            points.append(np.zeros(3, dtype=np.float64))
            valid.append(False)
            confidences.append(0.0)
            sample_counts.append(int(len(xs_world)))
            continue

        local_points = pointmap[ys_world, xs_world]
        point = np.average(local_points, axis=0, weights=weights)
        sampled_conf = float(np.average(conf_values, weights=weights))
        points.append(point.astype(np.float64))
        valid.append(True)
        confidences.append(sampled_conf)
        sample_counts.append(int(len(xs_world)))

    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(valid, dtype=bool),
        np.asarray(confidences, dtype=np.float64),
        np.asarray(sample_counts, dtype=np.int32),
    )


def smplx_bbox_to_image_params(bbox_xywh: np.ndarray,
                              img_width: int,
                              img_height: int,
                              model_focal,
                              model_princpt,
                              input_body_shape) -> Tuple[np.ndarray, np.ndarray]:
    """Convert SMPLest-X virtual camera params to full-image focal/principal point."""
    focal = np.array([
        model_focal[0] / input_body_shape[1] * bbox_xywh[2],
        model_focal[1] / input_body_shape[0] * bbox_xywh[3],
    ], dtype=np.float64)
    princpt = np.array([
        model_princpt[0] / input_body_shape[1] * bbox_xywh[2] + bbox_xywh[0],
        model_princpt[1] / input_body_shape[0] * bbox_xywh[3] + bbox_xywh[1],
    ], dtype=np.float64)
    return focal, princpt


def project_smplx_joints_to_image(joints_cam: np.ndarray,
                                  focal: np.ndarray,
                                  princpt: np.ndarray) -> np.ndarray:
    """Project SMPLest-X camera-space joints using SMPLest virtual intrinsics."""
    z = np.clip(joints_cam[:, 2], 1e-6, None)
    u = focal[0] * joints_cam[:, 0] / z + princpt[0]
    v = focal[1] * joints_cam[:, 1] / z + princpt[1]
    return np.stack([u, v], axis=1)


def load_smplx_frame(data_dir: str, frame_id: str) -> Optional[Dict]:
    """Load refined SMPL-X parameters for a frame, if available."""
    npz_path = resolve_data_dir(data_dir) / frame_id / 'smplx' / f'{frame_id}_smplx.npz'
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}
