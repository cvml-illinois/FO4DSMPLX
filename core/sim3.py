"""Sim(3) / Umeyama helpers used by SMPL-X world alignment."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def apply_similarity_transform(
    points: np.ndarray,
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Apply similarity transform: P' = scale * R @ P + t."""
    points_flat = points.reshape(-1, 3)
    transformed = scale * (R @ points_flat.T).T + t
    return transformed.reshape(points.shape)


def umeyama_similarity_transform(
    src: np.ndarray,
    tgt: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Weighted Umeyama similarity: tgt ≈ scale * R @ src + t."""
    if len(src) < 3:
        raise ValueError(f'Need at least 3 points for Umeyama, got {len(src)}')

    if weights is None:
        weights = np.ones(len(src), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / max(weights.sum(), 1e-12)

    src_mean = np.average(src, axis=0, weights=weights)
    tgt_mean = np.average(tgt, axis=0, weights=weights)
    src_centered = src - src_mean
    tgt_centered = tgt - tgt_mean

    cov = (tgt_centered * weights[:, None]).T @ src_centered
    u, singular_values, vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        S[2, 2] = -1.0
    R = u @ S @ vt

    var_src = np.sum(weights * np.sum(src_centered ** 2, axis=1))
    scale = float(np.dot(singular_values, np.diag(S)) / max(var_src, 1e-12))
    t = tgt_mean - scale * (R @ src_mean)
    return scale, R.astype(np.float64), t.astype(np.float64)


def _umeyama_sample_is_degenerate(
    points: np.ndarray,
    *,
    min_spread: float = 1e-6,
    min_rank2_ratio: float = 1e-4,
) -> bool:
    """Reject samples that do not span a stable 3D similarity estimate."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return True
    centered = points - points.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    if len(singular_values) < 2:
        return True
    if singular_values[0] <= min_spread:
        return True
    if singular_values[1] / max(singular_values[0], 1e-12) <= min_rank2_ratio:
        return True
    return False


def ransac_umeyama(
    src: np.ndarray,
    tgt: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    n_iters: int = 1000,
    inlier_thresh: float = 0.05,
    min_inliers: int = 100,
    sample_size: int = 6,
    seed: int = 0,
    weighted_sampling: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """RANSAC wrapper around Umeyama similarity estimation."""
    n = len(src)
    if n < sample_size:
        raise ValueError(f'Need at least {sample_size} points for RANSAC Umeyama, got {n}')

    rng = np.random.default_rng(seed)
    if weights is None:
        sample_weights_all = np.ones(n, dtype=np.float64)
    else:
        sample_weights_all = np.asarray(weights, dtype=np.float64).reshape(-1)
        sample_weights_all = np.clip(sample_weights_all, 0.0, None)
        if len(sample_weights_all) != n:
            raise ValueError(f'Weights length {len(sample_weights_all)} != number of points {n}')
        if sample_weights_all.sum() <= 1e-12:
            sample_weights_all = np.ones(n, dtype=np.float64)
    best_inliers = None
    best_count = -1
    best_model = None
    best_score = (-np.inf, -np.inf, -np.inf)

    sample_probs = None
    if weighted_sampling and weights is not None:
        sample_probs = sample_weights_all / max(sample_weights_all.sum(), 1e-12)

    for _ in range(n_iters):
        if sample_probs is not None:
            idx = rng.choice(n, size=sample_size, replace=False, p=sample_probs)
        else:
            idx = rng.choice(n, size=sample_size, replace=False)
        if _umeyama_sample_is_degenerate(src[idx]) or _umeyama_sample_is_degenerate(tgt[idx]):
            continue
        try:
            scale, R, t = umeyama_similarity_transform(
                src[idx],
                tgt[idx],
                sample_weights_all[idx],
            )
        except ValueError:
            continue

        pred = apply_similarity_transform(src, scale, R, t)
        residuals = np.linalg.norm(pred - tgt, axis=1)
        inliers = residuals <= inlier_thresh
        count = int(inliers.sum())
        if count == 0:
            continue
        weighted_inlier_sum = float(sample_weights_all[inliers].sum())
        weighted_residual = float(np.average(
            residuals[inliers],
            weights=sample_weights_all[inliers],
        ))
        score = (weighted_inlier_sum, float(count), -weighted_residual)
        if score > best_score:
            best_score = score
            best_count = count
            best_inliers = inliers
            best_model = (scale, R, t)

    if best_model is None or best_count < min_inliers:
        raise ValueError(
            f'RANSAC Umeyama failed: best inliers={best_count}, need>={min_inliers}'
        )

    inlier_idx = np.flatnonzero(best_inliers)
    scale, R, t = umeyama_similarity_transform(
        src[inlier_idx],
        tgt[inlier_idx],
        sample_weights_all[inlier_idx],
    )
    pred = apply_similarity_transform(src, scale, R, t)
    inlier_mask = np.linalg.norm(pred - tgt, axis=1) <= inlier_thresh
    return scale, R, t, inlier_mask
