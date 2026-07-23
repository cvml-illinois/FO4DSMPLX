"""Temporal Sim(3) refinement for SMPL-X world alignment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from core.sim3 import apply_similarity_transform
from core.smplx_canonicalize import load_smplx_frame_for_align
from core.smplx_export import write_mesh_ply
from core.smplx_mesh import load_smplx_faces, load_smplx_j_regressor
from core.smplx_paths import resolve_data_dir
from core.smplx_align_source import (
    resolve_joints_cam_for_alignment,
    resolve_mesh_for_alignment,
)
from utils.file_io import ensure_dir


def _smplx_world_npz_path(prepared: Path, frame_id: str) -> Path:
    return prepared / frame_id / 'smplx' / f'{frame_id}_smplx_world.npz'


def _smplx_world_ply_path(prepared: Path, frame_id: str) -> Path:
    return prepared / frame_id / 'smplx' / f'{frame_id}_smplx_world.ply'


def _temporal_pass1_dir(prepared: Path) -> Path:
    return prepared / 'smplx' / 'debug' / 'temporal' / 'pass1'


def _temporal_pass2_dir(prepared: Path) -> Path:
    return prepared / 'smplx' / 'debug' / 'temporal' / 'pass2'


@dataclass
class Sim3FrameRecord:
    frame_id: str
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    num_inliers: int
    num_joints: int
    inlier_ratio: float
    mean_joint_residual: float
    mean_dpg_conf: float
    src_centroid: np.ndarray
    q_srt: float = 1.0
    is_outlier: bool = False
    refined_scale: Optional[float] = None
    refined_rotation: Optional[np.ndarray] = None
    refined_translation: Optional[np.ndarray] = None


@dataclass
class TemporalRefineResult:
    mode: str
    global_scale: float
    global_rotation: np.ndarray
    global_translation: np.ndarray
    num_frames: int
    num_outliers: int
    frame_records: List[Sim3FrameRecord] = field(default_factory=list)


@dataclass
class Sim3OutlierMasks:
    """Per-component temporal outlier flags for Sim(3) refinement."""

    combined: np.ndarray
    scale: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(rotation, dtype=np.float64)).as_quat()


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.asarray(quaternion, dtype=np.float64)).as_matrix()


def rotation_geodesic_angle(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    relative = rotation_a @ rotation_b.T
    cos_angle = (np.trace(relative) - 1.0) / 2.0
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.arccos(cos_angle))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    if len(values) == 0:
        raise ValueError('weighted_median requires at least one value')
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    cutoff = 0.5 * sorted_weights.sum()
    idx = int(np.searchsorted(cumulative, cutoff))
    idx = min(idx, len(sorted_values) - 1)
    return float(sorted_values[idx])


def weighted_component_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).ravel()
    return np.array([
        weighted_median(values[:, dim], weights)
        for dim in range(values.shape[1])
    ], dtype=np.float64)


def _align_quaternion_signs(quaternions: np.ndarray) -> np.ndarray:
    aligned = np.asarray(quaternions, dtype=np.float64).copy()
    if len(aligned) == 0:
        return aligned
    reference = aligned[0] / max(np.linalg.norm(aligned[0]), 1e-12)
    aligned[0] = reference
    for idx in range(1, len(aligned)):
        q = aligned[idx]
        norm = max(np.linalg.norm(q), 1e-12)
        q = q / norm
        if np.dot(q, reference) < 0.0:
            q = -q
        aligned[idx] = q
    return aligned


def weighted_quaternion_average(quaternions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    quaternions = _align_quaternion_signs(quaternions)
    weights = np.asarray(weights, dtype=np.float64).ravel()
    if weights.sum() <= 0:
        weights = np.ones(len(quaternions), dtype=np.float64)

    matrix = np.zeros((4, 4), dtype=np.float64)
    for quaternion, weight in zip(quaternions, weights):
        q = quaternion / max(np.linalg.norm(quaternion), 1e-12)
        matrix += weight * np.outer(q, q)

    _, eigvecs = np.linalg.eigh(matrix)
    avg = eigvecs[:, -1]
    return avg / max(np.linalg.norm(avg), 1e-12)


def mad_outlier_mask(values: np.ndarray, mad_k: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    median = np.median(values)
    deviations = np.abs(values - median)
    mad = np.median(deviations)
    if mad < 1e-12:
        # Degenerate MAD (nearly-constant series, common for WHAC cam scales):
        # fall back so true spikes still flag.
        std = float(np.std(values))
        if std < 1e-12:
            threshold = max(1e-6, 0.02 * max(abs(median), 1e-6))
        else:
            threshold = mad_k * std
        return deviations > threshold
    threshold = mad_k * 1.4826 * mad
    return deviations > threshold


def _robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    if len(values) == 0:
        return values.copy()
    median = np.median(values)
    deviations = np.abs(values - median)
    mad = np.median(deviations)
    if mad < 1e-12:
        # Scoring only: treat as constant (avoid endpoint/residual ties tanking q_srt).
        return np.zeros(len(values), dtype=np.float64)
    return deviations / (1.4826 * mad)


def _normalize_local_neighbors(num_neighbors: int) -> int:
    """Force a positive even neighbor count (2 => 1 before + 1 after)."""
    n = max(int(num_neighbors), 2)
    if n % 2 == 1:
        n += 1
    return n


def _current_scale(rec: Sim3FrameRecord) -> float:
    return float(rec.refined_scale if rec.refined_scale is not None else rec.scale)


def _current_rotation(rec: Sim3FrameRecord) -> np.ndarray:
    if rec.refined_rotation is not None:
        return np.asarray(rec.refined_rotation, dtype=np.float64)
    return np.asarray(rec.rotation, dtype=np.float64)


def _current_translation(rec: Sim3FrameRecord) -> np.ndarray:
    if rec.refined_translation is not None:
        return np.asarray(rec.refined_translation, dtype=np.float64)
    return np.asarray(rec.translation, dtype=np.float64)


def _neighbor_index_lists(idx: int, n: int, half: int) -> Tuple[List[int], List[int]]:
    left = list(range(max(0, idx - half), idx))
    right = list(range(idx + 1, min(n, idx + half + 1)))
    return left, right


def _predict_vector_from_neighbors(
    values: np.ndarray,
    idx: int,
    half: int,
) -> np.ndarray:
    """Linear least-squares prediction of a vector series from local neighbors."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    left, right = _neighbor_index_lists(idx, n, half)
    neighbor_idx = left + right
    if not neighbor_idx:
        return values[idx].copy()
    if len(neighbor_idx) == 1:
        return values[neighbor_idx[0]].copy()

    xs = np.asarray(neighbor_idx, dtype=np.float64)
    ys = values[neighbor_idx]
    x_mean = xs.mean()
    y_mean = ys.mean(axis=0)
    denom = float(np.sum((xs - x_mean) ** 2))
    if denom < 1e-12:
        return y_mean.copy()
    slope = ((xs - x_mean)[:, None] * (ys - y_mean)).sum(axis=0) / denom
    return y_mean + slope * (float(idx) - x_mean)


def _predict_rotation_from_neighbors(
    rotations: Sequence[np.ndarray],
    idx: int,
    half: int,
) -> np.ndarray:
    """Predict rotation at idx from left/right neighbor averages + slerp."""
    n = len(rotations)
    left, right = _neighbor_index_lists(idx, n, half)
    if not left and not right:
        return np.asarray(rotations[idx], dtype=np.float64).copy()

    def _avg(indices: Sequence[int]) -> np.ndarray:
        if len(indices) == 1:
            return np.asarray(rotations[indices[0]], dtype=np.float64)
        quats = np.stack([rotation_to_quaternion(rotations[i]) for i in indices], axis=0)
        # Closer neighbors get higher weight.
        weights = np.array([1.0 / max(abs(i - idx), 1) for i in indices], dtype=np.float64)
        return quaternion_to_rotation(weighted_quaternion_average(quats, weights))

    if left and right:
        left_r = _avg(left)
        right_r = _avg(right)
        alpha = (idx - left[-1]) / max(right[0] - left[-1], 1)
        return _slerp_rotations(left_r, right_r, float(alpha))
    if left:
        return _avg(left)
    return _avg(right)


def _local_translation_residuals_from_values(
    translations: np.ndarray,
    *,
    num_neighbors: int = 2,
) -> np.ndarray:
    translations = np.asarray(translations, dtype=np.float64)
    n = len(translations)
    residuals = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return residuals
    half = _normalize_local_neighbors(num_neighbors) // 2
    for idx in range(n):
        predicted = _predict_vector_from_neighbors(translations, idx, half)
        residuals[idx] = float(np.linalg.norm(translations[idx] - predicted))
    return residuals


def _local_rotation_residuals_from_values(
    rotations: Sequence[np.ndarray],
    *,
    num_neighbors: int = 2,
) -> np.ndarray:
    n = len(rotations)
    residuals = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return residuals
    half = _normalize_local_neighbors(num_neighbors) // 2
    for idx in range(n):
        predicted = _predict_rotation_from_neighbors(rotations, idx, half)
        residuals[idx] = rotation_geodesic_angle(rotations[idx], predicted)
    return residuals


def _local_translation_residuals(
    records: Sequence[Sim3FrameRecord],
    *,
    num_neighbors: int = 2,
) -> np.ndarray:
    translations = np.stack([_current_translation(rec) for rec in records], axis=0)
    return _local_translation_residuals_from_values(translations, num_neighbors=num_neighbors)


def _local_rotation_residuals(
    records: Sequence[Sim3FrameRecord],
    *,
    num_neighbors: int = 2,
) -> np.ndarray:
    rotations = [_current_rotation(rec) for rec in records]
    return _local_rotation_residuals_from_values(rotations, num_neighbors=num_neighbors)


def compute_q_srt(
    records: Sequence[Sim3FrameRecord],
    *,
    local_neighbors: int = 2,
) -> np.ndarray:
    """SRT-based smoothness quality scores for the current refined (or raw) Sim(3)."""
    n = len(records)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
    translations = np.stack([_current_translation(rec) for rec in records], axis=0)
    rotations = [_current_rotation(rec) for rec in records]

    # Scale term is always global; R/t terms use local residuals.
    z_s = _robust_z(scales)
    z_t = _robust_z(_local_translation_residuals_from_values(
        translations, num_neighbors=local_neighbors
    ))
    z_r = _robust_z(_local_rotation_residuals_from_values(
        rotations, num_neighbors=local_neighbors
    ))
    outlierness = np.sqrt((z_s ** 2 + z_t ** 2 + z_r ** 2) / 3.0)
    return 1.0 / (1.0 + outlierness)


def assign_q_srt(
    records: Sequence[Sim3FrameRecord],
    *,
    local_neighbors: int = 2,
) -> None:
    scores = compute_q_srt(records, local_neighbors=local_neighbors)
    for rec, score in zip(records, scores):
        rec.q_srt = float(score)


def mean_q_srt(records: Sequence[Sim3FrameRecord]) -> float:
    if not records:
        return 0.0
    return float(np.mean([rec.q_srt for rec in records]))


def detect_sim3_outlier_masks(
    records: Sequence[Sim3FrameRecord],
    *,
    mad_k: float,
    min_vote: int = 2,
    local_neighbors: int = 2,
) -> Sim3OutlierMasks:
    """Detect outliers: GLOBAL scale MAD, LOCAL R/t residual MAD, vote >= min_vote.

    Scale detection is always global (absolute scales vs clip median/MAD) on every
    outlier pass. Rotation/translation use local neighbor prediction residuals only.
    """
    n = len(records)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return Sim3OutlierMasks(empty, empty, empty, empty)

    scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
    # GLOBAL only — never use local scale residuals for outlier detection.
    scale_mask = mad_outlier_mask(scales, mad_k)
    translation_mask = mad_outlier_mask(
        _local_translation_residuals(records, num_neighbors=local_neighbors),
        mad_k,
    )
    rotation_mask = mad_outlier_mask(
        _local_rotation_residuals(records, num_neighbors=local_neighbors),
        mad_k,
    )

    votes = (
        scale_mask.astype(np.int32)
        + translation_mask.astype(np.int32)
        + rotation_mask.astype(np.int32)
    )
    combined = votes >= int(min_vote)
    return Sim3OutlierMasks(
        combined=combined,
        scale=scale_mask,
        translation=translation_mask,
        rotation=rotation_mask,
    )


def detect_sim3_outliers(
    records: Sequence[Sim3FrameRecord],
    *,
    mad_k: float,
    min_vote: int = 2,
    local_neighbors: int = 2,
) -> np.ndarray:
    return detect_sim3_outlier_masks(
        records,
        mad_k=mad_k,
        min_vote=min_vote,
        local_neighbors=local_neighbors,
    ).combined


def mad_k_schedule(num_passes: int, mad_k_start: float, mad_k_end: float) -> np.ndarray:
    num_passes = max(int(num_passes), 1)
    return np.linspace(float(mad_k_start), float(mad_k_end), num_passes, dtype=np.float64)


def aggregate_global_scale(
    records: Sequence[Sim3FrameRecord],
    inlier_mask: np.ndarray,
) -> float:
    """q_srt-weighted median scale from inlier frames."""
    if not records:
        raise ValueError('aggregate_global_scale requires at least one frame record')

    selected = [rec for rec, keep in zip(records, inlier_mask) if keep]
    if not selected:
        selected = list(records)

    weights = np.array([max(rec.q_srt, 1e-6) for rec in selected], dtype=np.float64)
    scales = np.array([_current_scale(rec) for rec in selected], dtype=np.float64)
    return weighted_median(scales, weights)


def correct_translation_for_scale_change(
    translation: np.ndarray,
    scale_old: float,
    scale_new: float,
    rotation: np.ndarray,
    src_centroid: np.ndarray,
) -> np.ndarray:
    """Preserve world centroid when forcing a new scale: t' = t + (s-s*) R μ_src."""
    delta = (float(scale_old) - float(scale_new)) * (
        np.asarray(rotation, dtype=np.float64) @ np.asarray(src_centroid, dtype=np.float64)
    )
    return np.asarray(translation, dtype=np.float64) + delta


def correct_translation_for_rotation_change(
    translation: np.ndarray,
    scale: float,
    rotation_old: np.ndarray,
    rotation_new: np.ndarray,
    src_centroid: np.ndarray,
) -> np.ndarray:
    """Preserve world centroid when changing R: t' = t + s (R - R') μ_src."""
    mu = np.asarray(src_centroid, dtype=np.float64)
    r_old = np.asarray(rotation_old, dtype=np.float64)
    r_new = np.asarray(rotation_new, dtype=np.float64)
    delta = float(scale) * ((r_old - r_new) @ mu)
    return np.asarray(translation, dtype=np.float64) + delta


def _effective_odd_window(window: int) -> int:
    window = int(window)
    if window <= 1:
        return 0
    if window % 2 == 0:
        window += 1
    return window


def smooth_translations_weighted(
    translations: np.ndarray,
    weights: np.ndarray,
    window: int,
) -> np.ndarray:
    """Quality-weighted sliding median on translation vectors."""
    translations = np.asarray(translations, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).ravel()
    n = len(translations)
    if n == 0 or window <= 1:
        return translations.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    smoothed = np.zeros_like(translations)
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        local_t = translations[lo:hi]
        local_w = weights[lo:hi]
        smoothed[idx] = weighted_component_median(local_t, local_w)
    return smoothed


def smooth_rotations_weighted(
    rotations: np.ndarray,
    weights: np.ndarray,
    window: int,
) -> np.ndarray:
    """Quality-weighted sliding-window quaternion average on rotation matrices."""
    rotations = np.asarray(rotations, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).ravel()
    n = len(rotations)
    if n == 0 or window <= 1:
        return rotations.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    smoothed = np.zeros_like(rotations)
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        local_r = rotations[lo:hi]
        local_w = weights[lo:hi]
        quats = np.stack([rotation_to_quaternion(r) for r in local_r], axis=0)
        avg_quat = weighted_quaternion_average(quats, local_w)
        smoothed[idx] = quaternion_to_rotation(avg_quat)
    return smoothed


def _neighbor_inlier_indices(
    idx: int,
    outlier_mask: np.ndarray,
) -> Tuple[Optional[int], Optional[int]]:
    n = len(outlier_mask)
    prev_idx = idx - 1
    next_idx = idx + 1
    while prev_idx >= 0 and outlier_mask[prev_idx]:
        prev_idx -= 1
    while next_idx < n and outlier_mask[next_idx]:
        next_idx += 1
    prev_valid = prev_idx if prev_idx >= 0 else None
    next_valid = next_idx if next_idx < n else None
    return prev_valid, next_valid


def _slerp_rotations(rot_a: np.ndarray, rot_b: np.ndarray, alpha: float) -> np.ndarray:
    quat_a = rotation_to_quaternion(rot_a)
    quat_b = rotation_to_quaternion(rot_b)
    aligned = _align_quaternion_signs(np.stack([quat_a, quat_b], axis=0))
    rot_prev = Rotation.from_quat(aligned[0])
    rot_next = Rotation.from_quat(aligned[1])
    return Slerp(
        [0.0, 1.0],
        Rotation.concatenate([rot_prev, rot_next]),
    )([alpha]).as_matrix()[0]


def interpolate_outlier_sim3(
    records: Sequence[Sim3FrameRecord],
    outlier_mask: np.ndarray,
) -> None:
    """Replace all SRT components on flagged frames via neighbor interpolation."""
    n = len(records)
    if n == 0:
        return

    outlier_mask = np.asarray(outlier_mask, dtype=bool)
    for idx, is_outlier in enumerate(outlier_mask):
        if not is_outlier:
            continue

        prev_idx, next_idx = _neighbor_inlier_indices(idx, outlier_mask)
        if prev_idx is not None and next_idx is not None:
            alpha = (idx - prev_idx) / (next_idx - prev_idx)
            interp_scale = (
                (1.0 - alpha) * _current_scale(records[prev_idx])
                + alpha * _current_scale(records[next_idx])
            )
            interp_translation = (
                (1.0 - alpha) * _current_translation(records[prev_idx])
                + alpha * _current_translation(records[next_idx])
            )
            interp_rotation = _slerp_rotations(
                _current_rotation(records[prev_idx]),
                _current_rotation(records[next_idx]),
                alpha,
            )
        elif prev_idx is not None:
            interp_scale = _current_scale(records[prev_idx])
            interp_translation = _current_translation(records[prev_idx])
            interp_rotation = _current_rotation(records[prev_idx])
        elif next_idx is not None:
            interp_scale = _current_scale(records[next_idx])
            interp_translation = _current_translation(records[next_idx])
            interp_rotation = _current_rotation(records[next_idx])
        else:
            continue

        records[idx].refined_scale = float(interp_scale)
        records[idx].refined_translation = np.asarray(interp_translation, dtype=np.float64).copy()
        records[idx].refined_rotation = np.asarray(interp_rotation, dtype=np.float64).copy()


@dataclass
class TemporalSettings:
    """Toggle-based Pass-2 temporal refinement settings."""

    enabled: bool = False
    outlier_detection: bool = True
    num_outlier_passes: int = 3
    outlier_mad_k_start: float = 2.5
    outlier_mad_k_end: float = 3.0
    outlier_min_vote: int = 2
    outlier_local_neighbors: int = 2
    outlier_min_frames: int = 3
    outlier_interpolate: bool = True
    rotation_smooth: bool = False
    rotation_smooth_window: int = 5
    translation_smooth: bool = False
    translation_smooth_window: int = 5
    smooth_passes: int = 1
    global_scale: bool = True

    @classmethod
    def from_config(cls, config) -> 'TemporalSettings':
        from utils.config import Config

        if isinstance(config, dict):
            data = config

            def _get(path: str, default=None):
                value = data
                for key in path.split('.'):
                    if isinstance(value, dict) and key in value:
                        value = value[key]
                    else:
                        return default
                return value
        else:
            if not isinstance(config, Config):
                config = Config(config)

            def _get(path: str, default=None):
                return config.get(path, default)

        prefix = 'stage_1.smplx.align.temporal'
        return cls(
            enabled=bool(_get(f'{prefix}.enabled', False)),
            outlier_detection=bool(_get(f'{prefix}.outlier_detection', True)),
            num_outlier_passes=int(_get(f'{prefix}.num_outlier_passes', 3)),
            outlier_mad_k_start=float(_get(f'{prefix}.outlier_mad_k_start', 2.5)),
            outlier_mad_k_end=float(_get(f'{prefix}.outlier_mad_k_end', 3.0)),
            outlier_min_vote=int(_get(f'{prefix}.outlier_min_vote', 2)),
            outlier_local_neighbors=_normalize_local_neighbors(
                int(_get(f'{prefix}.outlier_local_neighbors', 2))
            ),
            outlier_min_frames=int(_get(f'{prefix}.outlier_min_frames', 3)),
            outlier_interpolate=bool(_get(f'{prefix}.outlier_interpolate', True)),
            rotation_smooth=bool(_get(f'{prefix}.rotation_smooth', False)),
            rotation_smooth_window=int(_get(f'{prefix}.rotation_smooth_window', 5)),
            translation_smooth=bool(_get(f'{prefix}.translation_smooth', False)),
            translation_smooth_window=int(_get(f'{prefix}.translation_smooth_window', 5)),
            smooth_passes=max(int(_get(f'{prefix}.smooth_passes', 1)), 1),
            global_scale=bool(_get(f'{prefix}.global_scale', True)),
        )

    def summary(self) -> str:
        if not self.enabled:
            return 'off'
        parts = []
        if self.outlier_detection:
            parts.append(
                f'outlier_detect(x{self.num_outlier_passes},'
                f'k={self.outlier_mad_k_start:.2f}-{self.outlier_mad_k_end:.2f},'
                f'vote>={self.outlier_min_vote},nn={self.outlier_local_neighbors})'
            )
        if self.outlier_interpolate:
            parts.append('outlier_interp')
        if self.rotation_smooth:
            parts.append(f'rot_smooth(w={self.rotation_smooth_window})')
        if self.translation_smooth:
            parts.append(f't_smooth(w={self.translation_smooth_window})')
        if self.rotation_smooth or self.translation_smooth:
            parts.append(f'smooth_passes={self.smooth_passes}')
        if self.global_scale:
            parts.append('global_scale')
        return '+'.join(parts) if parts else 'enabled'


def _q_srt_weights(records: Sequence[Sim3FrameRecord]) -> np.ndarray:
    return np.array([max(rec.q_srt, 1e-6) for rec in records], dtype=np.float64)


def _median_rotation(rotations: Sequence[np.ndarray], weights: Optional[np.ndarray] = None) -> np.ndarray:
    rotations = [np.asarray(r, dtype=np.float64) for r in rotations]
    if not rotations:
        return np.eye(3, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(rotations), dtype=np.float64)
    return quaternion_to_rotation(
        weighted_quaternion_average(
            np.stack([rotation_to_quaternion(r) for r in rotations], axis=0),
            np.asarray(weights, dtype=np.float64),
        )
    )


def _angles_to_median(rotations: Sequence[np.ndarray], median_rotation: np.ndarray) -> np.ndarray:
    return np.array(
        [rotation_geodesic_angle(r, median_rotation) for r in rotations],
        dtype=np.float64,
    )


class SmplxSim3TemporalRefiner:
    """Pass-2 temporal refinement for per-frame SMPL-X Sim(3) alignment."""

    def __init__(self,
                 settings: Optional[TemporalSettings] = None,
                 export_debug: bool = True,
                 align_source: str = 'cam',
                 repo_root: Optional[str] = None):
        self.settings = settings or TemporalSettings()
        self.export_debug = bool(export_debug)
        self.align_source = str(align_source).lower()
        self.repo_root = str(repo_root) if repo_root else None
        self._debug_data_dir: Optional[str] = None

    @classmethod
    def from_config(cls, config) -> 'SmplxSim3TemporalRefiner':
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        return cls(
            settings=TemporalSettings.from_config(config),
            export_debug=config.get('stage_1.smplx.align.export_debug', True),
            align_source=config.get('stage_1.smplx.align.source', 'cam'),
            repo_root=str(config.get(
                'stage_1.smplx.repo_root',
                Path(__file__).resolve().parent.parent / 'third_party' / 'SMPLest-X',
            )),
        )

    def refine(
        self,
        records: List[Sim3FrameRecord],
        *,
        data_dir: Optional[str] = None,
    ) -> TemporalRefineResult:
        if not self.settings.enabled:
            return self._identity_result(records)

        if len(records) < self.settings.outlier_min_frames:
            print(
                f'  Temporal refine skipped: {len(records)} frame(s) < '
                f'min_frames={self.settings.outlier_min_frames}'
            )
            return self._identity_result(records)

        local_nn = self.settings.outlier_local_neighbors
        self._debug_data_dir = data_dir
        for rec in records:
            rec.refined_scale = float(rec.scale)
            rec.refined_rotation = np.asarray(rec.rotation, dtype=np.float64).copy()
            rec.refined_translation = np.asarray(rec.translation, dtype=np.float64).copy()
            rec.is_outlier = False
        assign_q_srt(records, local_neighbors=local_nn)
        print(f'  mean q_srt after init: {mean_q_srt(records):.4f}')

        outlier_mask = np.zeros(len(records), dtype=bool)
        if self.settings.outlier_detection or self.settings.outlier_interpolate:
            schedule = mad_k_schedule(
                self.settings.num_outlier_passes,
                self.settings.outlier_mad_k_start,
                self.settings.outlier_mad_k_end,
            )
            for pass_idx, mad_k in enumerate(schedule, start=1):
                pre_scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
                pre_rots = [_current_rotation(rec).copy() for rec in records]
                pre_trans = np.stack([_current_translation(rec) for rec in records], axis=0)

                if self.settings.outlier_detection:
                    component_masks = detect_sim3_outlier_masks(
                        records,
                        mad_k=float(mad_k),
                        min_vote=self.settings.outlier_min_vote,
                        local_neighbors=local_nn,
                    )
                    outlier_mask = component_masks.combined
                else:
                    outlier_mask = np.zeros(len(records), dtype=bool)

                for rec, is_outlier in zip(records, outlier_mask):
                    rec.is_outlier = bool(is_outlier)

                if self.settings.outlier_interpolate:
                    interpolate_outlier_sim3(records, outlier_mask)

                assign_q_srt(records, local_neighbors=local_nn)
                print(
                    f'  mean q_srt after outlier pass {pass_idx:02d} '
                    f'(mad_k={float(mad_k):.2f}): {mean_q_srt(records):.4f}'
                )

                if self.export_debug and data_dir is not None:
                    export_pass2_outlier_pass_debug(
                        data_dir,
                        records,
                        pass_idx=pass_idx,
                        mad_k=float(mad_k),
                        outlier_mask=outlier_mask,
                        pre_scales=pre_scales,
                        pre_rotations=pre_rots,
                        pre_translations=pre_trans,
                    )

        inlier_mask = ~outlier_mask
        global_scale_val = float(records[0].refined_scale)

        if self.settings.global_scale:
            pre_scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
            pre_trans = np.stack([_current_translation(rec) for rec in records], axis=0)
            global_scale_val = aggregate_global_scale(records, inlier_mask)
            for rec in records:
                scale_old = _current_scale(rec)
                rotation = _current_rotation(rec)
                translation = _current_translation(rec)
                rec.refined_scale = global_scale_val
                rec.refined_translation = correct_translation_for_scale_change(
                    translation,
                    scale_old,
                    global_scale_val,
                    rotation,
                    rec.src_centroid,
                )
            assign_q_srt(records, local_neighbors=local_nn)
            print(
                f'  mean q_srt after global scale + t refine: {mean_q_srt(records):.4f}'
            )
            if self.export_debug and data_dir is not None:
                export_pass2_global_scale_debug(
                    data_dir,
                    records,
                    global_scale=global_scale_val,
                    pre_scales=pre_scales,
                    pre_translations=pre_trans,
                )

        rot_window = _effective_odd_window(self.settings.rotation_smooth_window)
        trans_window = _effective_odd_window(self.settings.translation_smooth_window)
        do_rot = self.settings.rotation_smooth and rot_window > 1
        do_trans = self.settings.translation_smooth and trans_window > 1
        if do_rot or do_trans:
            for smooth_pass in range(1, self.settings.smooth_passes + 1):
                if do_rot:
                    pre_rots = [_current_rotation(rec).copy() for rec in records]
                    pre_trans = np.stack(
                        [_current_translation(rec) for rec in records], axis=0
                    )
                    weights = _q_srt_weights(records)
                    rotations = np.stack(pre_rots, axis=0)
                    smoothed = smooth_rotations_weighted(rotations, weights, rot_window)
                    for rec, rotation_new, rotation_old in zip(records, smoothed, pre_rots):
                        scale = _current_scale(rec)
                        translation = _current_translation(rec)
                        rec.refined_rotation = rotation_new.copy()
                        rec.refined_translation = correct_translation_for_rotation_change(
                            translation,
                            scale,
                            rotation_old,
                            rotation_new,
                            rec.src_centroid,
                        )
                    assign_q_srt(records, local_neighbors=local_nn)
                    print(
                        f'  mean q_srt after rotation smooth pass {smooth_pass:02d} '
                        f'+ t refine: {mean_q_srt(records):.4f}'
                    )
                    if self.export_debug and data_dir is not None:
                        export_pass2_rotation_smooth_debug(
                            data_dir,
                            records,
                            pre_rotations=pre_rots,
                            pre_translations=pre_trans,
                            pass_idx=smooth_pass,
                        )

                if do_trans:
                    pre_trans = np.stack(
                        [_current_translation(rec) for rec in records], axis=0
                    )
                    weights = _q_srt_weights(records)
                    smoothed = smooth_translations_weighted(
                        pre_trans, weights, trans_window
                    )
                    for rec, translation in zip(records, smoothed):
                        rec.refined_translation = translation.copy()
                    assign_q_srt(records, local_neighbors=local_nn)
                    print(
                        f'  mean q_srt after translation smooth pass {smooth_pass:02d}: '
                        f'{mean_q_srt(records):.4f}'
                    )
                    if self.export_debug and data_dir is not None:
                        export_pass2_translation_smooth_debug(
                            data_dir,
                            records,
                            pre_translations=pre_trans,
                            pass_idx=smooth_pass,
                        )

        ref_rotation = np.asarray(records[0].refined_rotation, dtype=np.float64)
        ref_translation = np.asarray(records[0].refined_translation, dtype=np.float64)
        return TemporalRefineResult(
            mode=self.settings.summary(),
            global_scale=global_scale_val,
            global_rotation=ref_rotation,
            global_translation=ref_translation,
            num_frames=len(records),
            num_outliers=int(outlier_mask.sum()),
            frame_records=records,
        )

    def _identity_result(self, records: List[Sim3FrameRecord]) -> TemporalRefineResult:
        for rec in records:
            rec.is_outlier = False
            rec.refined_scale = rec.scale
            rec.refined_rotation = np.asarray(rec.rotation, dtype=np.float64).copy()
            rec.refined_translation = np.asarray(rec.translation, dtype=np.float64).copy()
        if records:
            assign_q_srt(records, local_neighbors=self.settings.outlier_local_neighbors)
        if not records:
            identity = np.eye(3, dtype=np.float64)
            return TemporalRefineResult(
                mode='off',
                global_scale=1.0,
                global_rotation=identity,
                global_translation=np.zeros(3, dtype=np.float64),
                num_frames=0,
                num_outliers=0,
                frame_records=records,
            )
        return TemporalRefineResult(
            mode='off',
            global_scale=records[0].scale,
            global_rotation=np.asarray(records[0].rotation, dtype=np.float64).copy(),
            global_translation=np.asarray(records[0].translation, dtype=np.float64).copy(),
            num_frames=len(records),
            num_outliers=0,
            frame_records=records,
        )

    def apply_to_scene(
        self,
        data_dir: str,
        repo_root: str,
        refine_result: TemporalRefineResult,
    ) -> None:
        if not self.settings.enabled or refine_result.mode in ('off', 'none', 'false'):
            return

        prepared = resolve_data_dir(data_dir)
        repo_root = self.repo_root or repo_root

        faces = load_smplx_faces(repo_root)
        j_regressor = load_smplx_j_regressor(repo_root)

        for rec in refine_result.frame_records:
            assert rec.refined_scale is not None
            assert rec.refined_rotation is not None
            assert rec.refined_translation is not None

            smplx = load_smplx_frame_for_align(
                str(prepared), rec.frame_id, align_source=self.align_source
            )
            if smplx is None:
                continue

            joints_sim3 = resolve_joints_cam_for_alignment(
                smplx, j_regressor, align_source=self.align_source
            )
            mesh_src = resolve_mesh_for_alignment(smplx, align_source=self.align_source)
            mesh_world = apply_similarity_transform(
                mesh_src, rec.refined_scale, rec.refined_rotation, rec.refined_translation
            )
            joints_world = apply_similarity_transform(
                np.asarray(joints_sim3, dtype=np.float64),
                rec.refined_scale,
                rec.refined_rotation,
                rec.refined_translation,
            )

            out_npz = _smplx_world_npz_path(prepared, rec.frame_id)
            existing = np.load(out_npz, allow_pickle=True)
            payload = {key: existing[key] for key in existing.files}
            payload.update({
                'mesh_world': mesh_world.astype(np.float32),
                'joints_world': joints_world.astype(np.float32),
                'scale': np.float32(rec.refined_scale),
                'rotation': rec.refined_rotation.astype(np.float32),
                'translation': rec.refined_translation.astype(np.float32),
                'sim3_source': refine_result.mode,
                'sim3_q_srt': np.float32(rec.q_srt),
                'sim3_is_outlier': np.bool_(rec.is_outlier),
                'sim3_raw_scale': np.float32(rec.scale),
                'sim3_raw_rotation': np.asarray(rec.rotation, dtype=np.float32),
                'sim3_raw_translation': np.asarray(rec.translation, dtype=np.float32),
            })
            payload.pop('sim3_quality_score', None)
            np.savez(str(out_npz), **payload)
            write_mesh_ply(mesh_world, faces, _smplx_world_ply_path(prepared, rec.frame_id))


def _segment_color(a_outlier: bool, b_outlier: bool) -> str:
    if a_outlier and b_outlier:
        return 'red'
    if (not a_outlier) and (not b_outlier):
        return 'green'
    return 'orange'


def _plot_contiguous_srt(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    outlier_mask: np.ndarray,
) -> None:
    """Plot all frames contiguously; color each segment by endpoint outlier status."""
    outlier_mask = np.asarray(outlier_mask, dtype=bool)
    x = np.asarray(x)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n == 0:
        return

    legend_seen = set()
    for i in range(n - 1):
        color = _segment_color(bool(outlier_mask[i]), bool(outlier_mask[i + 1]))
        label = None
        if color not in legend_seen:
            if color == 'green':
                label = 'inlier-inlier'
            elif color == 'red':
                label = 'outlier-outlier'
            else:
                label = 'inlier-outlier'
            legend_seen.add(color)
        ax.plot(
            [x[i], x[i + 1]],
            [y[i], y[i + 1]],
            '-',
            color=color,
            linewidth=1.5,
            label=label,
            zorder=1,
        )

    inlier = ~outlier_mask
    if inlier.any():
        ax.scatter(
            x[inlier],
            y[inlier],
            c='green',
            s=28,
            zorder=3,
            label='inlier' if 'inlier' not in legend_seen else None,
        )
    if outlier_mask.any():
        ax.scatter(
            x[outlier_mask],
            y[outlier_mask],
            c='red',
            s=28,
            zorder=3,
            label='outlier' if 'outlier' not in legend_seen else None,
        )


def export_pass2_outlier_pass_debug(
    data_dir: str,
    records: Sequence[Sim3FrameRecord],
    *,
    pass_idx: int,
    mad_k: float,
    outlier_mask: np.ndarray,
    pre_scales: np.ndarray,
    pre_rotations: Sequence[np.ndarray],
    pre_translations: np.ndarray,
) -> Path:
    prepared = resolve_data_dir(data_dir)
    debug_dir = _temporal_pass2_dir(prepared)
    ensure_dir(debug_dir)

    x = np.arange(len(records))
    outlier_mask = np.asarray(outlier_mask, dtype=bool)
    post_scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
    post_rots = [_current_rotation(rec) for rec in records]
    post_trans = np.stack([_current_translation(rec) for rec in records], axis=0)
    post_t_norms = np.linalg.norm(post_trans, axis=1)
    pre_t_norms = np.linalg.norm(pre_translations, axis=1)
    median_r = _median_rotation(post_rots, _q_srt_weights(records))
    post_angles = np.degrees(_angles_to_median(post_rots, median_r))
    pre_angles = np.degrees(_angles_to_median(pre_rotations, median_r))
    q_scores = np.array([rec.q_srt for rec in records], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    _plot_contiguous_srt(axes[0, 0], x, post_scales, outlier_mask)
    if outlier_mask.any():
        axes[0, 0].scatter(
            x[outlier_mask],
            pre_scales[outlier_mask],
            c='gray',
            alpha=0.45,
            s=40,
            label='pre-interp outlier',
            zorder=0,
        )
    axes[0, 0].set_title('Scale (global MAD)')
    axes[0, 0].legend(fontsize=7)

    _plot_contiguous_srt(axes[0, 1], x, post_angles, outlier_mask)
    if outlier_mask.any():
        axes[0, 1].scatter(
            x[outlier_mask],
            pre_angles[outlier_mask],
            c='gray',
            alpha=0.45,
            s=40,
            label='pre-interp outlier',
            zorder=0,
        )
    axes[0, 1].set_title('Rotation angle to median R (deg)')
    axes[0, 1].legend(fontsize=7)

    _plot_contiguous_srt(axes[1, 0], x, post_t_norms, outlier_mask)
    if outlier_mask.any():
        axes[1, 0].scatter(
            x[outlier_mask],
            pre_t_norms[outlier_mask],
            c='gray',
            alpha=0.45,
            s=40,
            label='pre-interp outlier',
            zorder=0,
        )
    axes[1, 0].set_title('Translation norm')
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].bar(x, q_scores, color='green')
    axes[1, 1].set_title(f'q_srt (mean={float(np.mean(q_scores)):.4f})')

    fig.suptitle(f'Pass-2 outlier pass {pass_idx:02d} (mad_k={mad_k:.2f})')
    fig.tight_layout()
    out_path = debug_dir / f'outlier_pass_{pass_idx:02d}_mad{mad_k:.2f}.png'
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def export_pass2_global_scale_debug(
    data_dir: str,
    records: Sequence[Sim3FrameRecord],
    *,
    global_scale: float,
    pre_scales: np.ndarray,
    pre_translations: np.ndarray,
) -> Path:
    prepared = resolve_data_dir(data_dir)
    debug_dir = _temporal_pass2_dir(prepared)
    ensure_dir(debug_dir)

    x = np.arange(len(records))
    post_scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
    post_t = np.linalg.norm(
        np.stack([_current_translation(rec) for rec in records], axis=0),
        axis=1,
    )
    pre_t = np.linalg.norm(pre_translations, axis=1)
    q_scores = np.array([rec.q_srt for rec in records], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(x, pre_scales, 'o-', color='gray', alpha=0.5, label='pre')
    axes[0].plot(x, post_scales, 'o-', color='green', label='s*')
    axes[0].axhline(global_scale, color='C1', linestyle=':', linewidth=2, label='s*')
    axes[0].set_title('Scale')
    axes[0].legend(fontsize=7)

    axes[1].plot(x, pre_t, 'o-', color='gray', alpha=0.5, label='pre Δs')
    axes[1].plot(x, post_t, 'o-', color='green', label='post Δs')
    axes[1].set_title('Translation norm')
    axes[1].legend(fontsize=7)

    axes[2].bar(x, q_scores, color='green')
    axes[2].set_title(f'q_srt (mean={float(np.mean(q_scores)):.4f})')

    fig.suptitle('Pass-2 global scale + analytic t')
    fig.tight_layout()
    out_path = debug_dir / '01_global_scale.png'
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def export_pass2_rotation_smooth_debug(
    data_dir: str,
    records: Sequence[Sim3FrameRecord],
    *,
    pre_rotations: Sequence[np.ndarray],
    pre_translations: np.ndarray,
    pass_idx: int = 1,
) -> Path:
    prepared = resolve_data_dir(data_dir)
    debug_dir = _temporal_pass2_dir(prepared)
    ensure_dir(debug_dir)

    x = np.arange(len(records))
    post_rots = [_current_rotation(rec) for rec in records]
    median_r = _median_rotation(pre_rotations)
    pre_angles = np.degrees(_angles_to_median(pre_rotations, median_r))
    post_angles = np.degrees(_angles_to_median(post_rots, median_r))
    pre_t = np.linalg.norm(pre_translations, axis=1)
    post_t = np.linalg.norm(
        np.stack([_current_translation(rec) for rec in records], axis=0),
        axis=1,
    )
    q_scores = np.array([rec.q_srt for rec in records], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(x, pre_angles, 'o-', color='gray', alpha=0.5, label='pre')
    axes[0].plot(x, post_angles, 'o-', color='green', label='smoothed')
    axes[0].set_title('Rotation angle to median R (deg)')
    axes[0].legend(fontsize=7)

    axes[1].plot(x, pre_t, 'o-', color='gray', alpha=0.5, label='pre ΔR')
    axes[1].plot(x, post_t, 'o-', color='green', label='post ΔR')
    axes[1].set_title('Translation norm')
    axes[1].legend(fontsize=7)

    axes[2].bar(x, q_scores, color='green')
    axes[2].set_title(f'q_srt (mean={float(np.mean(q_scores)):.4f})')

    fig.suptitle(f'Pass-2 rotation smooth + analytic t (pass {pass_idx:02d})')
    fig.tight_layout()
    out_path = debug_dir / f'02_rotation_smooth_pass_{pass_idx:02d}.png'
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def export_pass2_translation_smooth_debug(
    data_dir: str,
    records: Sequence[Sim3FrameRecord],
    *,
    pre_translations: np.ndarray,
    pass_idx: int = 1,
) -> Path:
    prepared = resolve_data_dir(data_dir)
    debug_dir = _temporal_pass2_dir(prepared)
    ensure_dir(debug_dir)

    x = np.arange(len(records))
    pre_t = np.linalg.norm(pre_translations, axis=1)
    post_t = np.linalg.norm(
        np.stack([_current_translation(rec) for rec in records], axis=0),
        axis=1,
    )
    q_scores = np.array([rec.q_srt for rec in records], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(x, pre_t, 'o-', color='gray', alpha=0.5, label='pre-smooth')
    axes[0].plot(x, post_t, 'o-', color='green', label='smoothed')
    axes[0].set_title('Translation norm')
    axes[0].legend(fontsize=7)

    axes[1].bar(x, q_scores, color='green')
    axes[1].set_title(f'q_srt (mean={float(np.mean(q_scores)):.4f})')

    fig.suptitle(f'Pass-2 translation smooth (pass {pass_idx:02d})')
    fig.tight_layout()
    out_path = debug_dir / f'03_translation_smooth_pass_{pass_idx:02d}.png'
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def export_sim3_trajectory_debug(
    data_dir: str,
    records: Sequence[Sim3FrameRecord],
    *,
    mode: str = 'pass1_raw',
    global_scale: Optional[float] = None,
    plot_global_scale: bool = False,
    include_refined: bool = False,
) -> Path:
    """Write Pass-1 Sim(3) trajectory JSON + PNG graphs under temporal/pass1/."""
    prepared = Path(data_dir)
    debug_dir = _temporal_pass1_dir(prepared)
    ensure_dir(debug_dir)

    if not records:
        return debug_dir

    frame_ids = [rec.frame_id for rec in records]
    raw_scales = [rec.scale for rec in records]
    raw_translations = [np.asarray(rec.translation, dtype=np.float64) for rec in records]
    raw_t_norms = [float(np.linalg.norm(t)) for t in raw_translations]
    median_rotation = _median_rotation(
        [rec.rotation for rec in records],
        np.ones(len(records), dtype=np.float64),
    )
    raw_rot_angles = [
        rotation_geodesic_angle(rec.rotation, median_rotation) for rec in records
    ]

    refined_scales = []
    refined_t_norms = []
    refined_rot_angles = []
    if include_refined:
        refined_scales = [
            rec.refined_scale for rec in records if rec.refined_scale is not None
        ]
        refined_t_norms = [
            float(np.linalg.norm(rec.refined_translation))
            for rec in records
            if rec.refined_translation is not None
        ]
        refined_rot_angles = [
            rotation_geodesic_angle(rec.refined_rotation, median_rotation)
            for rec in records
            if rec.refined_rotation is not None
        ]

    if global_scale is None and raw_scales:
        global_scale = float(np.median(raw_scales))

    trajectory = {
        'mode': mode,
        'global_scale': global_scale,
        'num_frames': len(records),
        'frames': [
            {
                'frame_id': rec.frame_id,
                'raw_scale': float(rec.scale),
                'raw_translation': np.asarray(rec.translation, dtype=np.float64).tolist(),
                'raw_rotation_quat': rotation_to_quaternion(rec.rotation).tolist(),
                'refined_scale': (
                    float(rec.refined_scale) if rec.refined_scale is not None else None
                ),
                'refined_translation': (
                    np.asarray(rec.refined_translation, dtype=np.float64).tolist()
                    if rec.refined_translation is not None else None
                ),
                'refined_rotation_quat': (
                    rotation_to_quaternion(rec.refined_rotation).tolist()
                    if rec.refined_rotation is not None else None
                ),
                'inlier_ratio': float(rec.inlier_ratio),
                'mean_joint_residual': float(rec.mean_joint_residual),
                'mean_dpg_conf': float(rec.mean_dpg_conf),
                'q_srt': float(rec.q_srt),
                'is_outlier': bool(rec.is_outlier),
            }
            for rec in records
        ],
    }
    with open(debug_dir / 'sim3_trajectory.json', 'w', encoding='utf-8') as handle:
        json.dump(trajectory, handle, indent=2)

    x = np.arange(len(frame_ids))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].plot(x, raw_scales, 'o-', label='pass1 raw')
    if refined_scales:
        axes[0, 0].plot(x, refined_scales, 's-', label='pass2 refined')
    if plot_global_scale and global_scale is not None:
        axes[0, 0].axhline(global_scale, color='C1', linestyle='--', label='global scale')
    axes[0, 0].set_title('Scale')
    axes[0, 0].legend()

    axes[0, 1].plot(x, raw_t_norms, 'o-', label='pass1 ||t||')
    if refined_t_norms:
        axes[0, 1].plot(x, refined_t_norms, 's-', label='pass2 ||t||')
    axes[0, 1].set_title('Translation norm')
    axes[0, 1].legend()

    raw_t = np.stack(raw_translations, axis=0)
    for dim, label in enumerate(('tx', 'ty', 'tz')):
        axes[0, 2].plot(x, raw_t[:, dim], 'o-', label=label)
    axes[0, 2].set_title('Translation components (pass1)')
    axes[0, 2].legend()

    axes[1, 0].plot(x, np.degrees(raw_rot_angles), 'o-', label='pass1 angle to median R')
    if refined_rot_angles:
        axes[1, 0].plot(
            x, np.degrees(refined_rot_angles), 's-', label='pass2 angle to median R'
        )
    axes[1, 0].set_title('Rotation geodesic angle (deg)')
    axes[1, 0].legend()

    axes[1, 1].plot(x, [rec.inlier_ratio for rec in records], 'o-', label='inlier ratio')
    axes[1, 1].plot(
        x, [rec.mean_joint_residual for rec in records], 's-', label='mean joint residual'
    )
    axes[1, 1].set_title('Pass-1 fit quality')
    axes[1, 1].legend()
    tick_step = max(1, len(frame_ids) // 8)
    axes[1, 1].set_xticks(x[::tick_step])
    axes[1, 1].set_xticklabels(
        [frame_ids[i] for i in range(0, len(frame_ids), tick_step)],
        rotation=45,
        ha='right',
        fontsize=7,
    )

    axes[1, 2].plot(x, [rec.mean_dpg_conf for rec in records], 'o-', label='mean DPG conf')
    axes[1, 2].set_title('Pass-1 DPG confidence')
    axes[1, 2].legend()

    fig.suptitle(f'Sim(3) trajectory ({mode})')
    fig.tight_layout()
    fig.savefig(debug_dir / 'sim3_trajectory.png', dpi=120)
    plt.close(fig)
    return debug_dir


def export_pass1_sim3_trajectory(
    data_dir: str,
    records: Sequence[Sim3FrameRecord],
) -> Path:
    """Export raw Pass-1 per-frame Sim(3) graphs (no Pass-2 refinement)."""
    return export_sim3_trajectory_debug(
        data_dir,
        records,
        mode='pass1_raw',
        include_refined=False,
        plot_global_scale=False,
    )


def sim3_parameter_std(records: Sequence[Sim3FrameRecord]) -> Dict[str, float]:
    if len(records) < 2:
        return {'scale_std': 0.0, 'translation_norm_std': 0.0, 'rotation_step_std_deg': 0.0}

    scales = np.array([_current_scale(rec) for rec in records], dtype=np.float64)
    t_norms = np.array(
        [np.linalg.norm(_current_translation(rec)) for rec in records],
        dtype=np.float64,
    )
    step_angles = []
    prev_rotation = _current_rotation(records[0])
    for rec in records[1:]:
        curr_rotation = _current_rotation(rec)
        step_angles.append(rotation_geodesic_angle(curr_rotation, prev_rotation))
        prev_rotation = curr_rotation
    return {
        'scale_std': float(np.std(scales)),
        'translation_norm_std': float(np.std(t_norms)),
        'rotation_step_std_deg': float(np.degrees(np.std(step_angles))) if step_angles else 0.0,
    }


def world_mesh_displacement_std(data_dir: str, frame_ids: Sequence[str]) -> float:
    prepared = resolve_data_dir(data_dir)
    displacements = []
    prev_mesh = None
    for frame_id in frame_ids:
        npz_path = _smplx_world_npz_path(prepared, frame_id)
        if not npz_path.is_file():
            continue
        mesh = np.load(npz_path)['mesh_world']
        if prev_mesh is not None:
            n = min(len(mesh), len(prev_mesh))
            disp = np.linalg.norm(mesh[:n] - prev_mesh[:n], axis=1).mean()
            displacements.append(float(disp))
        prev_mesh = mesh
    if not displacements:
        return 0.0
    return float(np.std(displacements))


def pelvis_world_trajectory_stats(
    data_dir: str,
    frame_ids: Sequence[str],
    *,
    pelvis_joint_index: int = 0,
) -> Dict[str, float]:
    """Summarize pelvis motion in aligned world meshes across a clip."""
    prepared = resolve_data_dir(data_dir)
    pelvis_points = []
    for frame_id in frame_ids:
        npz_path = _smplx_world_npz_path(prepared, frame_id)
        if not npz_path.is_file():
            continue
        data = np.load(npz_path, allow_pickle=True)
        if 'joints_world' in data:
            pelvis = np.asarray(data['joints_world'], dtype=np.float64)[pelvis_joint_index]
        else:
            mesh = np.asarray(data['mesh_world'], dtype=np.float64)
            pelvis = mesh.mean(axis=0)
        pelvis_points.append(pelvis)

    if len(pelvis_points) < 2:
        return {
            'pelvis_path_length': 0.0,
            'pelvis_step_std': 0.0,
            'pelvis_net_displacement': 0.0,
        }

    pelvis_arr = np.stack(pelvis_points, axis=0)
    steps = np.linalg.norm(np.diff(pelvis_arr, axis=0), axis=1)
    return {
        'pelvis_path_length': float(steps.sum()),
        'pelvis_step_std': float(steps.std()) if len(steps) > 1 else float(steps[0]),
        'pelvis_net_displacement': float(np.linalg.norm(pelvis_arr[-1] - pelvis_arr[0])),
    }
