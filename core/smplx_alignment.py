"""Per-frame SMPL-X mesh alignment to DPG monocular foreground (Sim(3) via joint RANSAC Umeyama)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
try:  # pragma: no cover - optional dependency for debug pointcloud export
    import trimesh
except ImportError:  # pragma: no cover
    trimesh = None

from core.sim3 import apply_similarity_transform, ransac_umeyama, umeyama_similarity_transform
from core.smplx_canonicalize import load_smplx_frame_for_align
from core.smplx_coords import (
    BODY_JOINT_NAMES,
    body_joint_indices_for_joints,
    load_frame_camera,
    load_smplx_frame,
    lookup_pointmap_at_pixels,
    lookup_pointmap_around_pixels,
    map_vitpose_coco17_to_body13,
    project_smplx_joints_to_image,
)
from core.smplx_cam_mesh_video import (
    composite_mesh_on_image,
    image_size_from_smplx,
    projection_intrinsics_for_smplx_fit,
)
from core.smplx_export import write_mesh_ply
from core.smplx_mesh import (
    load_smplx_faces,
    load_smplx_j_regressor,
    render_smplx_mesh_rgb_and_mask_camspace,
)
from core.smplx_paths import find_frame_source_image, resolve_data_dir, resolve_repo_root
from core.smplx_sim3_temporal import (
    Sim3FrameRecord,
    SmplxSim3TemporalRefiner,
    TemporalSettings,
    export_pass1_sim3_trajectory,
    sim3_parameter_std,
    world_mesh_displacement_std,
)
from core.vitpose_backend import ViTPoseBackend, ViTPoseDetection
from core.smplx_align_source import (
    resolve_joints_cam_for_alignment,
    resolve_joints_for_projection,
    resolve_mesh_for_alignment,
)
from utils.file_io import ensure_dir, find_frame_dirs
from utils.video import images_to_video


def _mean_inlier_joint_residual(
    src_joints: np.ndarray,
    tgt_joints: np.ndarray,
    valid: np.ndarray,
    inlier_mask: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    if valid.sum() == 0 or inlier_mask.sum() == 0:
        return float('inf')
    src = src_joints[valid][inlier_mask]
    tgt = tgt_joints[valid][inlier_mask]
    pred = apply_similarity_transform(src, scale, rotation, translation)
    return float(np.linalg.norm(pred - tgt, axis=1).mean())


@dataclass
class SmplxAlignResult:
    frame_id: str
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    num_inliers: int
    num_joints: int
    mesh_world_path: Path
    npz_path: Path
    debug_dir: Path
    inlier_ratio: float = 0.0
    mean_joint_residual: float = float('inf')
    mean_dpg_conf: float = 0.0
    src_centroid: Optional[np.ndarray] = None
    align_method: str = 'joints'
    vitpose_artifact_path: Optional[Path] = None
    vitpose_overlay_path: Optional[Path] = None


def _mean_sim3_residual(
    src: np.ndarray,
    tgt: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    if len(src) == 0:
        return float('inf')
    pred = apply_similarity_transform(src, scale, rotation, translation)
    return float(np.linalg.norm(pred - tgt, axis=1).mean())

def foreground_1view_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'pointcloud' / f'{frame_id}_foreground_1_view.npz'


def smplx_world_npz_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / f'{frame_id}_smplx_world.npz'


def smplx_world_ply_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / f'{frame_id}_smplx_world.ply'


def smplx_align_debug_dir(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / 'debug'


def vitpose_joints_npz_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / f'{frame_id}_vitpose_joints.npz'


def smplx_debug_root(data_dir: Path) -> Path:
    return data_dir / 'smplx' / 'debug'


def vitpose_overlay_video_path(data_dir: Path) -> Path:
    return smplx_debug_root(data_dir) / 'vitpose_overlay.mp4'


def vitpose_overlay_frames_dir(data_dir: Path) -> Path:
    return smplx_debug_root(data_dir) / 'vitpose_overlay_frames'


def smplx_joints_overlay_video_path(data_dir: Path) -> Path:
    return smplx_debug_root(data_dir) / 'smplx_joints_overlay.mp4'


def smplx_joints_overlay_frames_dir(data_dir: Path) -> Path:
    return smplx_debug_root(data_dir) / 'smplx_joints_overlay_frames'


def _resolve_vitpose_bbox(smplx: Dict, bbox_source: str) -> np.ndarray:
    bbox_source = str(bbox_source).lower()
    if bbox_source == 'raw' and 'bbox_xywh' in smplx:
        return np.asarray(smplx['bbox_xywh'], dtype=np.float32)
    if bbox_source == 'processed' and 'bbox_processed' in smplx:
        return np.asarray(smplx['bbox_processed'], dtype=np.float32)
    if 'bbox_processed' in smplx:
        return np.asarray(smplx['bbox_processed'], dtype=np.float32)
    if 'bbox_xywh' in smplx:
        return np.asarray(smplx['bbox_xywh'], dtype=np.float32)
    raise KeyError('SMPL-X frame is missing bbox_xywh / bbox_processed required for ViTPose')


def _synthesize_pelvis_world_from_hips(
    world_joints: np.ndarray,
    valid: np.ndarray,
    confidence: np.ndarray,
    sample_counts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    world_joints = np.asarray(world_joints, dtype=np.float64).copy()
    valid = np.asarray(valid, dtype=bool).copy()
    confidence = np.asarray(confidence, dtype=np.float64).copy()
    sample_counts = np.asarray(sample_counts, dtype=np.int32).copy()
    if len(world_joints) >= 3 and valid[1] and valid[2]:
        world_joints[0] = 0.5 * (world_joints[1] + world_joints[2])
        valid[0] = True
        confidence[0] = float(min(confidence[1], confidence[2]))
        sample_counts[0] = int(sample_counts[1] + sample_counts[2])
    else:
        valid[0] = False
        confidence[0] = 0.0
        sample_counts[0] = 0
    return world_joints, valid, confidence, sample_counts


def _collect_joint_correspondences(
    joints_sim3: np.ndarray,
    joints_proj: np.ndarray,
    smplx: Dict,
    pointmap: np.ndarray,
    mask: np.ndarray,
    image_size: Tuple[int, int],
    confidence: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build SMPL-X / DPG-world joint pairs via shared image pixels."""
    joints_all = np.asarray(joints_sim3, dtype=np.float64)
    body_idx = body_joint_indices_for_joints(joints_all)
    src_joints = joints_all[body_idx]
    proj_joints = np.asarray(joints_proj, dtype=np.float64)[body_idx]
    focal, princpt = projection_intrinsics_for_smplx_fit(
        smplx,
        fallback_image_size=image_size,
    )
    pixels = project_smplx_joints_to_image(proj_joints, focal, princpt)
    world_joints, valid, joint_conf = lookup_pointmap_at_pixels(
        pointmap, mask, pixels, image_size, confidence=confidence
    )
    names = np.array(BODY_JOINT_NAMES)
    return src_joints, world_joints, valid, names, body_idx, joint_conf


def _collect_vitpose_joint_correspondences(
    joints_sim3: np.ndarray,
    detection: ViTPoseDetection,
    pointmap: np.ndarray,
    mask: np.ndarray,
    image_size: Tuple[int, int],
    confidence: Optional[np.ndarray] = None,
    *,
    score_threshold: float = 0.05,
    window_radius: int = 4,
    min_window_samples: int = 1,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Build SMPL-X / DPG-world joint pairs from ViTPose detections."""
    joints_all = np.asarray(joints_sim3, dtype=np.float64)
    body_idx = body_joint_indices_for_joints(joints_all)
    src_joints = joints_all[body_idx]

    mapped_xy, mapped_scores, mapped_valid_2d = map_vitpose_coco17_to_body13(
        detection.keypoints_xy,
        detection.keypoint_scores,
        score_threshold=score_threshold,
    )
    world_joints, world_valid, dpg_conf, sample_counts = lookup_pointmap_around_pixels(
        pointmap,
        mask,
        mapped_xy,
        image_size,
        confidence=confidence,
        window_radius=window_radius,
        min_window_samples=min_window_samples,
    )
    world_joints, world_valid, dpg_conf, sample_counts = _synthesize_pelvis_world_from_hips(
        world_joints, world_valid, dpg_conf, sample_counts
    )
    valid = mapped_valid_2d & world_valid
    joint_weights = mapped_scores * np.clip(dpg_conf, 1e-6, None)
    joint_weights[~valid] = 0.0
    names = np.array(BODY_JOINT_NAMES)
    return (
        src_joints,
        world_joints,
        valid,
        names,
        body_idx,
        dpg_conf,
        joint_weights,
        mapped_xy,
        mapped_scores,
        mapped_valid_2d,
        world_valid,
        sample_counts,
    )


def estimate_sim3_from_joints(
    src_joints: np.ndarray,
    tgt_joints: np.ndarray,
    valid: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    use_ransac: bool = True,
    ransac_iters: int = 1000,
    inlier_thresh: float = 0.05,
    min_inliers: int = 6,
    sample_size: int = 4,
    seed: int = 0,
    ransac_weighted_sampling: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Sim(3) mapping src (SMPLest cam) -> tgt (DPG world)."""
    if valid.sum() < 3:
        raise ValueError(f'Need at least 3 valid joint correspondences, got {int(valid.sum())}')

    src = src_joints[valid]
    tgt = tgt_joints[valid]
    sample_weights = None
    if weights is not None:
        sample_weights = np.asarray(weights, dtype=np.float64)[valid]

    if use_ransac and len(src) >= sample_size:
        min_inliers = min(min_inliers, len(src))
        scale, R, t, inlier_mask = ransac_umeyama(
            src,
            tgt,
            weights=sample_weights,
            n_iters=ransac_iters,
            inlier_thresh=inlier_thresh,
            min_inliers=min_inliers,
            sample_size=min(sample_size, len(src)),
            seed=seed,
            weighted_sampling=ransac_weighted_sampling,
        )
    else:
        scale, R, t = umeyama_similarity_transform(src, tgt, weights=sample_weights)
        pred = apply_similarity_transform(src, scale, R, t)
        inlier_mask = np.linalg.norm(pred - tgt, axis=1) <= inlier_thresh

    return scale, R, t, inlier_mask


def _collect_dense_correspondences(
    mesh_cam: np.ndarray,
    smplx: Dict,
    pointmap: np.ndarray,
    mask: np.ndarray,
    image_size: Tuple[int, int],
    confidence: Optional[np.ndarray] = None,
    max_samples: int = 3000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build dense mesh_cam -> DPG world pairs via projected foreground pixels."""
    mesh_cam = np.asarray(mesh_cam, dtype=np.float64)
    focal, princpt = projection_intrinsics_for_smplx_fit(
        smplx,
        fallback_image_size=image_size,
    )
    pixels = project_mesh_to_pixels(mesh_cam, focal, princpt)
    h, w = image_size

    src_pts: List[np.ndarray] = []
    tgt_pts: List[np.ndarray] = []
    conf_vals: List[float] = []
    for i, (u, v) in enumerate(pixels):
        if mesh_cam[i, 2] <= 1e-4:
            continue
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < w and 0 <= vi < h):
            continue
        if not mask[vi, ui]:
            continue
        src_pts.append(mesh_cam[i])
        tgt_pts.append(pointmap[vi, ui])
        if confidence is not None:
            conf_vals.append(float(confidence[vi, ui]))
        else:
            conf_vals.append(1.0)

    if not src_pts:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    src = np.stack(src_pts, axis=0)
    tgt = np.stack(tgt_pts, axis=0)
    conf = np.asarray(conf_vals, dtype=np.float64)
    if len(src) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(src), max_samples, replace=False)
        src = src[idx]
        tgt = tgt[idx]
        conf = conf[idx]
    return src, tgt, conf


def estimate_sim3_from_dense(
    src_points: np.ndarray,
    tgt_points: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    use_ransac: bool = True,
    ransac_iters: int = 500,
    inlier_thresh: float = 0.05,
    min_inliers: int = 50,
    sample_size: int = 6,
    seed: int = 0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Sim(3) from dense partial-FG correspondences."""
    if len(src_points) < 3:
        raise ValueError(f'Need at least 3 dense correspondences, got {len(src_points)}')

    if use_ransac and len(src_points) >= sample_size:
        min_inliers = min(min_inliers, len(src_points))
        scale, R, t, inlier_mask = ransac_umeyama(
            src_points,
            tgt_points,
            weights=weights,
            n_iters=ransac_iters,
            inlier_thresh=inlier_thresh,
            min_inliers=min_inliers,
            sample_size=min(sample_size, len(src_points)),
            seed=seed,
        )
    else:
        scale, R, t = umeyama_similarity_transform(
            src_points, tgt_points, weights=weights
        )
        pred = apply_similarity_transform(src_points, scale, R, t)
        inlier_mask = np.linalg.norm(pred - tgt_points, axis=1) <= inlier_thresh

    return scale, R, t, inlier_mask


def estimate_translation_given_sim3(
    src_points: np.ndarray,
    tgt_points: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    inlier_thresh: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Solve translation only with fixed scale and rotation: tgt ≈ scale * R @ src + t.
    """
    src_points = np.asarray(src_points, dtype=np.float64)
    tgt_points = np.asarray(tgt_points, dtype=np.float64)
    if len(src_points) < 1:
        raise ValueError('Need at least 1 correspondence for translation solve')

    rotation = np.asarray(rotation, dtype=np.float64)
    transformed = float(scale) * (rotation @ src_points.T).T
    t_candidates = tgt_points - transformed

    if weights is None:
        weights = np.ones(len(src_points), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / max(float(weights.sum()), 1e-12)

    translation = np.average(t_candidates, axis=0, weights=weights)
    pred = transformed + translation
    inlier_mask = np.linalg.norm(pred - tgt_points, axis=1) <= inlier_thresh
    if inlier_mask.any():
        mean_residual = float(
            np.linalg.norm(pred[inlier_mask] - tgt_points[inlier_mask], axis=1).mean()
        )
    else:
        mean_residual = float(np.linalg.norm(pred - tgt_points, axis=1).mean())
    return translation.astype(np.float64), inlier_mask, mean_residual


def refine_frame_translation_fixed_sim3(
    data_dir: str,
    frame_id: str,
    repo_root: str,
    scale: float,
    rotation: np.ndarray,
    *,
    align_source: str = 'cam',
    use_dpg_confidence: bool = True,
    dense_max_samples: int = 3000,
    dense_inlier_thresh: float = 0.05,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """Re-estimate translation for one frame with fixed clip scale and rotation."""
    prepared = resolve_data_dir(data_dir)
    smplx = load_smplx_frame_for_align(str(prepared), frame_id, align_source=align_source)
    if smplx is None:
        raise FileNotFoundError(f'Missing SMPL-X fit: {frame_id}_smplx.npz')

    fg_path = foreground_1view_path(prepared, frame_id)
    if not fg_path.is_file():
        raise FileNotFoundError(f'Missing monocular foreground map: {fg_path}')

    fg = np.load(fg_path, allow_pickle=True)
    pointmap = fg['foreground_pointmap']
    mask = fg['foreground_mask'].astype(bool)
    confidence = fg['confidence'] if use_dpg_confidence and 'confidence' in fg else None
    if 'original_size' in fg:
        image_size = tuple(int(x) for x in fg['original_size'])
    else:
        _, _, image_size = load_frame_camera(str(prepared), frame_id)

    mesh_src = resolve_mesh_for_alignment(smplx, align_source=align_source)
    dense_src, dense_tgt, dense_conf = _collect_dense_correspondences(
        mesh_src,
        smplx,
        pointmap,
        mask,
        image_size,
        confidence=confidence,
        max_samples=dense_max_samples,
        seed=seed,
    )
    if len(dense_src) < 3:
        j_regressor = load_smplx_j_regressor(repo_root)
        joints_sim3 = resolve_joints_cam_for_alignment(
            smplx, j_regressor, align_source=align_source
        )
        joints_proj = resolve_joints_for_projection(
            smplx, j_regressor, align_source=align_source
        )
        src_joints, tgt_joints, valid, _, _, joint_conf = _collect_joint_correspondences(
            joints_sim3,
            joints_proj,
            smplx,
            pointmap,
            mask,
            image_size,
            confidence=confidence,
        )
        dense_src = src_joints[valid]
        dense_tgt = tgt_joints[valid]
        dense_conf = joint_conf[valid] if valid.any() else None

    if len(dense_src) < 1:
        raise ValueError(f'No correspondences for fixed-(s,R) translation refine: {frame_id}')

    weights = None
    if dense_conf is not None and len(dense_conf) == len(dense_src):
        weights = dense_conf / max(float(dense_conf.max()), 1e-6)

    translation, _, mean_residual = estimate_translation_given_sim3(
        dense_src,
        dense_tgt,
        scale,
        rotation,
        weights=weights,
        inlier_thresh=dense_inlier_thresh,
    )
    return translation, mean_residual


def estimate_sim3_hybrid(
    *,
    src_joints: np.ndarray,
    tgt_joints: np.ndarray,
    joint_valid: np.ndarray,
    joint_weights: Optional[np.ndarray],
    dense_src: np.ndarray,
    dense_tgt: np.ndarray,
    dense_conf: Optional[np.ndarray],
    use_ransac: bool,
    ransac_iters: int,
    inlier_thresh: float,
    min_inliers: int,
    sample_size: int,
    dense_min_points: int,
    dense_ransac_iters: int,
    dense_inlier_thresh: float,
    dense_min_inliers: int,
    seed: int,
    dense_align: bool,
    ransac_weighted_sampling: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, str, float, np.ndarray, int, np.ndarray]:
    """Pick joint or dense Sim(3) based on residual on shared evaluation points."""
    joint_scale, joint_R, joint_t, joint_inliers = estimate_sim3_from_joints(
        src_joints,
        tgt_joints,
        joint_valid,
        weights=joint_weights,
        use_ransac=use_ransac,
        ransac_iters=ransac_iters,
        inlier_thresh=inlier_thresh,
        min_inliers=min_inliers,
        sample_size=sample_size,
        seed=seed,
        ransac_weighted_sampling=ransac_weighted_sampling,
    )
    joint_residual = _mean_inlier_joint_residual(
        src_joints, tgt_joints, joint_valid, joint_inliers, joint_scale, joint_R, joint_t
    )
    best_scale, best_R, best_t = joint_scale, joint_R, joint_t
    best_method = 'joints'
    best_residual = joint_residual
    best_inliers = joint_inliers
    best_num_points = int(joint_valid.sum())

    if dense_align and len(dense_src) >= dense_min_points:
        dense_weights = None
        if dense_conf is not None and len(dense_conf) == len(dense_src):
            dense_weights = dense_conf / max(float(dense_conf.max()), 1e-6)
        dense_scale, dense_R, dense_t, dense_inliers = estimate_sim3_from_dense(
            dense_src,
            dense_tgt,
            dense_weights,
            use_ransac=use_ransac,
            ransac_iters=dense_ransac_iters,
            inlier_thresh=dense_inlier_thresh,
            min_inliers=dense_min_inliers,
            seed=seed,
        )
        eval_src = dense_src[dense_inliers] if dense_inliers.any() else dense_src
        eval_tgt = dense_tgt[dense_inliers] if dense_inliers.any() else dense_tgt
        dense_residual = _mean_sim3_residual(
            eval_src, eval_tgt, dense_scale, dense_R, dense_t
        )
        if dense_residual < best_residual:
            best_scale, best_R, best_t = dense_scale, dense_R, dense_t
            best_method = 'dense'
            best_residual = dense_residual
            best_inliers = dense_inliers
            best_num_points = len(dense_src)

    return (
        best_scale, best_R, best_t, best_method, best_residual,
        best_inliers, best_num_points, joint_inliers,
    )


def project_mesh_to_pixels(
    mesh_cam: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
) -> np.ndarray:
    z = np.clip(mesh_cam[:, 2], 1e-6, None)
    u = focal[0] * mesh_cam[:, 0] / z + princpt[0]
    v = focal[1] * mesh_cam[:, 1] / z + princpt[1]
    return np.stack([u, v], axis=1)


def composite_projected_mesh_points_on_image(
    background_bgr: np.ndarray,
    mesh_cam: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    *,
    alpha: float = 0.68,
    mesh_color_bgr: Tuple[int, int, int] = (140, 175, 210),
    max_points: Optional[int] = None,
    point_radius: int = 2,
) -> np.ndarray:
    """Fast CPU mesh overlay via projected vertex splats (no PyTorch3D)."""
    bg = background_bgr.astype(np.float32)
    h, w = bg.shape[:2]
    mesh_layer = bg.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    pixels = project_mesh_to_pixels(mesh_cam, focal, princpt)
    if max_points is not None and len(pixels) > max_points:
        idx = np.linspace(0, len(pixels) - 1, max_points, dtype=int)
        pixels = pixels[idx]

    for u, v in pixels:
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            cv2.circle(mesh_layer, (ui, vi), point_radius, mesh_color_bgr, -1)
            cv2.circle(mask, (ui, vi), point_radius, 255, -1)

    mask_bool = mask.astype(bool)
    if not mask_bool.any():
        return background_bgr

    blend = float(np.clip(alpha, 0.0, 1.0))
    out = bg.copy()
    out[mask_bool] = bg[mask_bool] * (1.0 - blend) + mesh_layer[mask_bool] * blend
    return np.clip(out, 0, 255).astype(np.uint8)


def save_joint_overlay_image(
    image_path: Path,
    pixels: np.ndarray,
    valid: np.ndarray,
    inlier_mask: np.ndarray,
    output_path: Path,
    joint_names: Optional[np.ndarray] = None,
) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')

    for i, (u, v) in enumerate(pixels):
        if not valid[i]:
            color = (128, 128, 128)
        elif inlier_mask[i]:
            color = (0, 220, 0)
        else:
            color = (0, 0, 255)
        cv2.circle(img, (int(round(u)), int(round(v))), 5, color, -1)
        if joint_names is not None:
            cv2.putText(
                img,
                str(joint_names[i]),
                (int(round(u)) + 6, int(round(v)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )

    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), img)


def save_smplx_joints_mesh_overlay_image(
    image_path: Path,
    pixels: np.ndarray,
    valid: np.ndarray,
    output_path: Path,
    *,
    mesh_cam: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    image_size: Tuple[int, int],
    faces: Optional[np.ndarray] = None,
    joint_names: Optional[np.ndarray] = None,
    mesh_overlay_alpha: float = 0.68,
    mesh_mode: str = 'full',
    device: str = 'cuda',
    point_radius: int = 5,
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    fast_mesh_point_radius: int = 2,
) -> None:
    """Composite projected SMPL-X mesh + body joints on the source frame.

    Joint colors: green = DPG correspondence found, red = no correspondence.
    Mesh is alpha-composited beneath the joint markers.

    ``mesh_mode='fast'`` splats projected vertices (CPU-friendly). ``full`` uses
    PyTorch3D rasterization (GPU-friendly).
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')

    h, w = image_size
    if img.shape[0] != h or img.shape[1] != w:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    mesh_mode = str(mesh_mode).lower()
    if mesh_mode == 'fast':
        mesh_color_bgr = (mesh_color[2], mesh_color[1], mesh_color[0])
        img = composite_projected_mesh_points_on_image(
            img,
            mesh_cam,
            focal,
            princpt,
            alpha=mesh_overlay_alpha,
            mesh_color_bgr=mesh_color_bgr,
            point_radius=fast_mesh_point_radius,
        )
    elif mesh_mode == 'full':
        if faces is None:
            raise ValueError('mesh_mode=full requires SMPL-X face indices')
        mesh_rgb, mesh_mask = render_smplx_mesh_rgb_and_mask_camspace(
            mesh_cam,
            faces,
            focal,
            princpt,
            image_size,
            device=device,
            mesh_color=mesh_color,
        )
        img = composite_mesh_on_image(
            img,
            mesh_rgb,
            mesh_mask,
            alpha=mesh_overlay_alpha,
        )
    else:
        raise ValueError(f'Unsupported mesh_mode={mesh_mode!r}; expected full or fast')

    valid_color = (0, 220, 0)
    invalid_color = (0, 0, 255)
    for i, (u, v) in enumerate(pixels):
        color = valid_color if valid[i] else invalid_color
        center = (int(round(u)), int(round(v)))
        cv2.circle(img, center, point_radius, color, -1)
        if joint_names is not None:
            cv2.putText(
                img,
                str(joint_names[i]),
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )

    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), img)


def save_pose_overlay_image(
    image_path: Path,
    pixels: np.ndarray,
    scores: np.ndarray,
    output_path: Path,
    *,
    joint_names: Optional[np.ndarray] = None,
    score_threshold: float = 0.05,
    point_radius: int = 5,
    bbox_xywh: Optional[np.ndarray] = None,
) -> None:
    """Render detected 2D joints directly on the source frame."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')

    if bbox_xywh is not None and len(bbox_xywh) == 4:
        x, y, w, h = np.asarray(bbox_xywh, dtype=np.float64)
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = int(round(x + w)), int(round(y + h))
        cv2.rectangle(img, (x0, y0), (x1, y1), (80, 160, 255), 1)

    pixels = np.asarray(pixels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    for idx, (pixel, score) in enumerate(zip(pixels, scores)):
        if not np.isfinite(pixel).all():
            continue
        u, v = pixel
        if score >= score_threshold:
            color = (0, 220, 0)
        else:
            color = (0, 165, 255)
        center = (int(round(u)), int(round(v)))
        cv2.circle(img, center, point_radius, color, -1)
        if joint_names is not None:
            cv2.putText(
                img,
                str(joint_names[idx]),
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )

    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), img)


def save_vitpose_artifact(
    output_path: Path,
    *,
    detection: ViTPoseDetection,
    mapped_pixels: np.ndarray,
    mapped_scores: np.ndarray,
    mapped_valid_2d: np.ndarray,
    world_joints: np.ndarray,
    world_valid: np.ndarray,
    dpg_confidence: np.ndarray,
    sample_counts: np.ndarray,
    joint_names: np.ndarray,
    alignment_inliers: np.ndarray,
    joint_weights: np.ndarray,
    joint_source: str = 'vitpose',
) -> Path:
    ensure_dir(output_path.parent)
    np.savez(
        str(output_path),
        raw_keypoints_xy=np.asarray(detection.keypoints_xy, dtype=np.float32),
        raw_keypoint_scores=np.asarray(detection.keypoint_scores, dtype=np.float32),
        raw_keypoint_names=np.asarray(detection.keypoint_names, dtype=object),
        mapped_keypoints_xy=np.asarray(mapped_pixels, dtype=np.float32),
        mapped_keypoint_scores=np.asarray(mapped_scores, dtype=np.float32),
        mapped_valid_2d=np.asarray(mapped_valid_2d, dtype=bool),
        mapped_world_joints=np.asarray(world_joints, dtype=np.float32),
        mapped_world_valid=np.asarray(world_valid, dtype=bool),
        mapped_dpg_confidence=np.asarray(dpg_confidence, dtype=np.float32),
        mapped_window_samples=np.asarray(sample_counts, dtype=np.int32),
        joint_names=np.asarray(joint_names, dtype=object),
        alignment_inliers=np.asarray(alignment_inliers, dtype=bool),
        alignment_joint_weights=np.asarray(joint_weights, dtype=np.float32),
        bbox_xywh=np.asarray(detection.bbox_xywh, dtype=np.float32),
        bbox_source=np.asarray(detection.bbox_source),
        config_path=np.asarray(str(detection.config_path)),
        checkpoint_path=np.asarray(str(detection.checkpoint_path)),
        joint_source=np.asarray(joint_source),
    )
    return output_path


def render_smplx_joints_overlay_for_frame(
    data_dir: Path,
    frame_id: str,
    repo_root: Path,
    *,
    align_source: str = 'auto',
    output_path: Optional[Path] = None,
    use_dpg_confidence: bool = True,
    mesh_overlay_alpha: float = 0.68,
    mesh_mode: str = 'auto',
    device: str = 'cuda',
) -> Optional[Path]:
    """Render projected SMPL-X mesh + body joints on the source frame.

    Uses the same projected-joint / DPG pointmap correspondence path as
    ``joint_source=projected`` alignment (pre-ViTPose). Green = DPG hit,
    red = no foreground at projected pixel. Mesh is composited at
    ``mesh_overlay_alpha`` beneath joint markers.
    """
    prepared = resolve_data_dir(data_dir)
    smplx = load_smplx_frame(str(prepared), frame_id)
    if smplx is None:
        return None

    fg_path = foreground_1view_path(prepared, frame_id)
    if not fg_path.is_file():
        raise FileNotFoundError(
            f'Missing monocular foreground map: {fg_path}. '
            f'Run the monocular (DPG lift) step first.'
        )

    fg = np.load(fg_path, allow_pickle=True)
    pointmap = fg['foreground_pointmap']
    mask = fg['foreground_mask'].astype(bool)
    confidence = fg['confidence'] if use_dpg_confidence and 'confidence' in fg else None
    if 'original_size' in fg:
        image_size = tuple(int(x) for x in fg['original_size'])
    else:
        _, _, image_size = load_frame_camera(str(prepared), frame_id)
    image_size = (
        int(image_size[0]),
        int(image_size[1]),
    ) if len(image_size) >= 2 else image_size_from_smplx(smplx, fallback=(480, 832))

    j_regressor = load_smplx_j_regressor(repo_root)
    joints_sim3 = resolve_joints_cam_for_alignment(
        smplx, j_regressor, align_source=align_source
    )
    joints_proj = resolve_joints_for_projection(
        smplx, j_regressor, align_source=align_source
    )
    _, _, valid, joint_names, body_idx, _ = _collect_joint_correspondences(
        joints_sim3,
        joints_proj,
        smplx,
        pointmap,
        mask,
        image_size,
        confidence=confidence,
    )
    focal, princpt = projection_intrinsics_for_smplx_fit(
        smplx,
        fallback_image_size=image_size,
    )
    alignment_pixels = project_smplx_joints_to_image(
        np.asarray(joints_proj, dtype=np.float64)[body_idx], focal, princpt
    )

    aligned_path = smplx_world_npz_path(prepared, frame_id)
    if aligned_path.is_file():
        aligned = np.load(aligned_path, allow_pickle=True)
        saved_source = str(aligned['joint_source']) if 'joint_source' in aligned else 'projected'
        if saved_source != 'vitpose' and 'valid_joints' in aligned:
            valid = np.asarray(aligned['valid_joints'], dtype=bool)

    if output_path is None:
        output_path = smplx_align_debug_dir(prepared, frame_id) / f'{frame_id}_joints_overlay.png'

    image_path = find_frame_source_image(prepared, frame_id)
    mesh_cam = np.asarray(smplx['mesh_cam'], dtype=np.float32)
    resolved_mesh_mode = str(mesh_mode).lower()
    if resolved_mesh_mode == 'auto':
        resolved_mesh_mode = 'fast' if str(device).lower() == 'cpu' else 'full'
    faces = load_smplx_faces(repo_root) if resolved_mesh_mode == 'full' else None
    save_smplx_joints_mesh_overlay_image(
        image_path,
        alignment_pixels,
        valid,
        output_path,
        mesh_cam=mesh_cam,
        faces=faces,
        focal=focal,
        princpt=princpt,
        image_size=image_size,
        joint_names=joint_names,
        mesh_overlay_alpha=mesh_overlay_alpha,
        mesh_mode=resolved_mesh_mode,
        device=device,
    )
    return output_path


def export_smplx_joints_debug_video(
    prepared_dir: Path,
    frame_ids: List[str],
    *,
    fps: float = 10.0,
) -> Optional[Path]:
    """Assemble per-frame projected SMPL-X joint overlays into a debug MP4."""
    frames_dir = smplx_joints_overlay_frames_dir(prepared_dir)
    ensure_dir(frames_dir)
    for old_frame in frames_dir.glob('*.png'):
        old_frame.unlink()

    copied = 0
    for frame_id in frame_ids:
        src = smplx_align_debug_dir(prepared_dir, frame_id) / f'{frame_id}_joints_overlay.png'
        if not src.is_file():
            continue
        dst = frames_dir / f'{frame_id}.png'
        img = cv2.imread(str(src))
        if img is None:
            continue
        cv2.imwrite(str(dst), img)
        copied += 1

    if copied == 0:
        return None
    output_path = smplx_joints_overlay_video_path(prepared_dir)
    ok = images_to_video(str(frames_dir), str(output_path), fps=max(int(round(fps)), 1))
    return output_path if ok else None


def export_vitpose_debug_video(
    prepared_dir: Path,
    frame_ids: List[str],
    *,
    fps: float = 10.0,
) -> Optional[Path]:
    """Assemble per-frame ViTPose overlays into a debug MP4."""
    frames_dir = vitpose_overlay_frames_dir(prepared_dir)
    ensure_dir(frames_dir)
    for old_frame in frames_dir.glob('*.png'):
        old_frame.unlink()

    copied = 0
    for frame_id in frame_ids:
        src = smplx_align_debug_dir(prepared_dir, frame_id) / f'{frame_id}_vitpose_overlay.png'
        if not src.is_file():
            continue
        dst = frames_dir / f'{frame_id}.png'
        img = cv2.imread(str(src))
        if img is None:
            continue
        cv2.imwrite(str(dst), img)
        copied += 1

    if copied == 0:
        return None
    output_path = vitpose_overlay_video_path(prepared_dir)
    ok = images_to_video(str(frames_dir), str(output_path), fps=max(int(round(fps)), 1))
    return output_path if ok else None


def save_mesh_projection_image(
    image_path: Path,
    mesh_cam: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    output_path: Path,
    max_points: int = 4000,
    point_radius: int = 1,
) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')

    pixels = project_mesh_to_pixels(mesh_cam, focal, princpt)
    h, w = img.shape[:2]
    if len(pixels) > max_points:
        idx = np.linspace(0, len(pixels) - 1, max_points, dtype=int)
        pixels = pixels[idx]

    for u, v in pixels:
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            cv2.circle(img, (ui, vi), point_radius, (255, 180, 0), -1)

    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), img)


def save_alignment_ply(
    partial_points: np.ndarray,
    mesh_world: np.ndarray,
    output_path: Path,
    max_mesh_points: int = 12000,
) -> None:
    if trimesh is None:
        raise ImportError('trimesh is required for debug alignment PLY export')
    ensure_dir(output_path.parent)
    if len(mesh_world) > max_mesh_points:
        idx = np.linspace(0, len(mesh_world) - 1, max_mesh_points, dtype=int)
        mesh_pts = mesh_world[idx]
    else:
        mesh_pts = mesh_world

    partial_colors = np.tile(np.array([160, 160, 160], dtype=np.uint8), (len(partial_points), 1))
    mesh_colors = np.tile(np.array([30, 180, 255], dtype=np.uint8), (len(mesh_pts), 1))
    combined = np.vstack([partial_points, mesh_pts])
    colors = np.vstack([partial_colors, mesh_colors])
    trimesh.PointCloud(combined, colors=colors).export(str(output_path))


def apply_sim3_to_frame(
    data_dir: str,
    frame_id: str,
    repo_root: str,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    sim3_source: str = 'manual',
    q_srt: float = 1.0,
    is_outlier: bool = False,
    raw_scale: Optional[float] = None,
    raw_rotation: Optional[np.ndarray] = None,
    raw_translation: Optional[np.ndarray] = None,
    align_source: str = 'auto',
) -> Path:
    """Apply a Sim(3) transform to one frame and update world alignment artifacts."""
    prepared = resolve_data_dir(data_dir)
    smplx = load_smplx_frame_for_align(str(prepared), frame_id, align_source=align_source)
    if smplx is None:
        raise FileNotFoundError(f'Missing SMPL-X fit: {frame_id}_smplx.npz')

    j_regressor = load_smplx_j_regressor(repo_root)
    joints_sim3 = resolve_joints_cam_for_alignment(smplx, j_regressor, align_source=align_source)

    mesh_src = resolve_mesh_for_alignment(smplx, align_source=align_source)
    mesh_world = apply_similarity_transform(mesh_src, scale, rotation, translation)
    joints_world = apply_similarity_transform(
        np.asarray(joints_sim3, dtype=np.float64),
        scale,
        rotation,
        translation,
    )

    faces = load_smplx_faces(repo_root)
    out_npz = smplx_world_npz_path(prepared, frame_id)
    out_ply = smplx_world_ply_path(prepared, frame_id)
    ensure_dir(out_npz.parent)

    payload = {
        'mesh_world': mesh_world.astype(np.float32),
        'joints_world': joints_world.astype(np.float32),
        'scale': np.float32(scale),
        'rotation': np.asarray(rotation, dtype=np.float32),
        'translation': np.asarray(translation, dtype=np.float32),
        'sim3_source': sim3_source,
        'sim3_q_srt': np.float32(q_srt),
        'sim3_is_outlier': np.bool_(is_outlier),
    }
    if out_npz.is_file():
        existing = np.load(out_npz, allow_pickle=True)
        for key in existing.files:
            if key not in payload:
                payload[key] = existing[key]
    if raw_scale is not None:
        payload['sim3_raw_scale'] = np.float32(raw_scale)
    if raw_rotation is not None:
        payload['sim3_raw_rotation'] = np.asarray(raw_rotation, dtype=np.float32)
    if raw_translation is not None:
        payload['sim3_raw_translation'] = np.asarray(raw_translation, dtype=np.float32)

    np.savez(str(out_npz), **payload)
    write_mesh_ply(mesh_world, faces, out_ply)
    return out_npz


def align_frame(
    data_dir: str,
    frame_id: str,
    repo_root: str,
    *,
    use_ransac: bool = True,
    ransac_iters: int = 1000,
    inlier_thresh: float = 0.05,
    min_inliers: int = 6,
    sample_size: int = 4,
    seed: int = 0,
    export_debug: bool = True,
    max_partial_points: int = 20000,
    use_dpg_confidence: bool = True,
    align_source: str = 'cam',
    joint_source: str = 'vitpose',
    joint_score_threshold: float = 0.05,
    vitpose_backend: Optional[ViTPoseBackend] = None,
    vitpose_bbox_source: str = 'processed',
    vitpose_window_radius: int = 4,
    vitpose_min_window_samples: int = 1,
    vitpose_overlay_radius_px: int = 5,
    dense_align: bool = True,
    dense_min_points: int = 50,
    dense_max_samples: int = 3000,
    dense_inlier_thresh: float = 0.05,
    dense_min_inliers: int = 50,
    dense_ransac_iters: int = 500,
    ransac_weighted_sampling: bool = True,
) -> SmplxAlignResult:
    """Align one SMPL-X mesh to DPG monocular foreground and export artifacts."""
    prepared = resolve_data_dir(data_dir)
    smplx = load_smplx_frame_for_align(str(prepared), frame_id, align_source=align_source)
    if smplx is None:
        raise FileNotFoundError(f'Missing SMPL-X fit: {frame_id}_smplx.npz')
    joint_source = str(joint_source).lower()

    fg_path = foreground_1view_path(prepared, frame_id)
    if not fg_path.is_file():
        raise FileNotFoundError(
            f'Missing monocular foreground map: {fg_path}. '
            f'Run the monocular (DPG lift) step first.'
        )

    fg = np.load(fg_path, allow_pickle=True)
    pointmap = fg['foreground_pointmap']
    mask = fg['foreground_mask'].astype(bool)
    confidence = fg['confidence'] if use_dpg_confidence and 'confidence' in fg else None
    if 'original_size' in fg:
        image_size = tuple(int(x) for x in fg['original_size'])
    else:
        _, _, image_size = load_frame_camera(str(prepared), frame_id)

    j_regressor = load_smplx_j_regressor(repo_root)
    joints_sim3 = resolve_joints_cam_for_alignment(smplx, j_regressor, align_source=align_source)
    image_path = find_frame_source_image(prepared, frame_id)

    detection = None
    joints_proj = None
    alignment_pixels = None
    joint_weights = None
    mapped_valid_2d = None
    world_valid = None
    sample_counts = None
    vitpose_artifact_path = None
    vitpose_overlay_path = None
    if joint_source == 'vitpose':
        if vitpose_backend is None:
            raise ValueError('joint_source=vitpose requires a ViTPose backend')
        bbox_xywh = _resolve_vitpose_bbox(smplx, vitpose_bbox_source)
        detection = vitpose_backend.infer(image_path, bbox_xywh)
        (
            src_joints,
            tgt_joints,
            valid,
            joint_names,
            body_idx,
            joint_conf,
            joint_weights,
            alignment_pixels,
            mapped_scores,
            mapped_valid_2d,
            world_valid,
            sample_counts,
        ) = _collect_vitpose_joint_correspondences(
            joints_sim3,
            detection,
            pointmap,
            mask,
            image_size,
            confidence=confidence,
            score_threshold=joint_score_threshold,
            window_radius=vitpose_window_radius,
            min_window_samples=vitpose_min_window_samples,
        )
        if not use_dpg_confidence:
            joint_weights = np.asarray(mapped_scores, dtype=np.float64)
            joint_weights[~valid] = 0.0
    else:
        joints_proj = resolve_joints_for_projection(smplx, j_regressor, align_source=align_source)
        src_joints, tgt_joints, valid, joint_names, body_idx, joint_conf = _collect_joint_correspondences(
            joints_sim3,
            joints_proj,
            smplx,
            pointmap,
            mask,
            image_size,
            confidence=confidence,
        )
        focal, princpt = projection_intrinsics_for_smplx_fit(
            smplx,
            fallback_image_size=image_size,
        )
        alignment_pixels = project_smplx_joints_to_image(
            np.asarray(joints_proj, dtype=np.float64)[body_idx], focal, princpt
        )

    mesh_cam = np.asarray(smplx['mesh_cam'], dtype=np.float64)
    dense_src, dense_tgt, dense_conf = _collect_dense_correspondences(
        mesh_cam,
        smplx,
        pointmap,
        mask,
        image_size,
        confidence=confidence,
        max_samples=dense_max_samples,
        seed=seed,
    )
    scale, R, t, align_method, mean_residual, best_inliers, num_corr, joint_inlier_mask_valid = (
        estimate_sim3_hybrid(
        src_joints=src_joints,
        tgt_joints=tgt_joints,
        joint_valid=valid,
        joint_weights=joint_weights,
        dense_src=dense_src,
        dense_tgt=dense_tgt,
        dense_conf=dense_conf if use_dpg_confidence else None,
        use_ransac=use_ransac,
        ransac_iters=ransac_iters,
        inlier_thresh=inlier_thresh,
        min_inliers=min_inliers,
        sample_size=sample_size,
        dense_min_points=dense_min_points,
        dense_ransac_iters=dense_ransac_iters,
        dense_inlier_thresh=dense_inlier_thresh,
        dense_min_inliers=dense_min_inliers,
        seed=seed,
        dense_align=dense_align,
        ransac_weighted_sampling=ransac_weighted_sampling,
        )
    )
    inlier_mask = np.zeros(len(valid), dtype=bool)
    inlier_mask[valid] = joint_inlier_mask_valid

    num_valid = int(valid.sum())
    num_inliers = int(best_inliers.sum())
    inlier_ratio = float(num_inliers / num_corr) if num_corr > 0 else 0.0
    mean_joint_residual = mean_residual
    if align_method == 'joints' and num_inliers > 0:
        mean_dpg_conf = float(joint_conf[valid][joint_inlier_mask_valid].mean())
    elif num_valid > 0:
        mean_dpg_conf = float(joint_conf[valid].mean())
    else:
        mean_dpg_conf = 0.0

    joints_sim3_arr = np.asarray(joints_sim3, dtype=np.float64)
    src_joints_arr = np.asarray(src_joints, dtype=np.float64)
    # μ_src must match Umeyama source joints (body13 for vitpose), not full SMPL-X (55).
    if valid.any():
        src_centroid = src_joints_arr[valid].mean(axis=0)
    elif len(src_joints_arr) > 0:
        src_centroid = src_joints_arr.mean(axis=0)
    else:
        src_centroid = joints_sim3_arr.mean(axis=0)

    mesh_src = resolve_mesh_for_alignment(smplx, align_source=align_source)
    mesh_world = apply_similarity_transform(mesh_src, scale, R, t)
    joints_world = apply_similarity_transform(joints_sim3_arr, scale, R, t)

    faces = load_smplx_faces(repo_root)
    out_npz = smplx_world_npz_path(prepared, frame_id)
    out_ply = smplx_world_ply_path(prepared, frame_id)
    ensure_dir(out_npz.parent)
    np.savez(
        str(out_npz),
        mesh_world=mesh_world.astype(np.float32),
        joints_world=joints_world.astype(np.float32),
        scale=np.float32(scale),
        rotation=R.astype(np.float32),
        translation=t.astype(np.float32),
        inlier_mask=inlier_mask.astype(bool),
        valid_joints=valid.astype(bool),
        joint_names=joint_names,
        body_joint_indices=body_idx,
        align_method=align_method,
        joint_source=np.asarray(joint_source),
    )
    write_mesh_ply(mesh_world, faces, out_ply)

    if joint_source == 'vitpose' and detection is not None:
        vitpose_artifact_path = save_vitpose_artifact(
            vitpose_joints_npz_path(prepared, frame_id),
            detection=detection,
            mapped_pixels=np.asarray(alignment_pixels, dtype=np.float64),
            mapped_scores=np.asarray(mapped_scores, dtype=np.float64),
            mapped_valid_2d=np.asarray(mapped_valid_2d, dtype=bool),
            world_joints=np.asarray(tgt_joints, dtype=np.float64),
            world_valid=np.asarray(world_valid, dtype=bool),
            dpg_confidence=np.asarray(joint_conf, dtype=np.float64),
            sample_counts=np.asarray(sample_counts, dtype=np.int32),
            joint_names=np.asarray(joint_names, dtype=object),
            alignment_inliers=inlier_mask.astype(bool),
            joint_weights=np.asarray(joint_weights, dtype=np.float64),
            joint_source=joint_source,
        )

    debug_dir = smplx_align_debug_dir(prepared, frame_id)
    if export_debug:
        ensure_dir(debug_dir)
        save_joint_overlay_image(
            image_path,
            np.asarray(alignment_pixels, dtype=np.float64),
            valid,
            inlier_mask,
            debug_dir / f'{frame_id}_joints_overlay.png',
            joint_names=joint_names,
        )
        if joint_source == 'vitpose' and detection is not None:
            vitpose_overlay_path = debug_dir / f'{frame_id}_vitpose_overlay.png'
            save_pose_overlay_image(
                image_path,
                detection.keypoints_xy,
                detection.keypoint_scores,
                vitpose_overlay_path,
                joint_names=detection.keypoint_names,
                score_threshold=joint_score_threshold,
                point_radius=vitpose_overlay_radius_px,
                bbox_xywh=detection.bbox_xywh,
            )
        focal, princpt = projection_intrinsics_for_smplx_fit(
            smplx,
            fallback_image_size=image_size,
        )
        save_mesh_projection_image(
            image_path,
            np.asarray(smplx['mesh_cam'], dtype=np.float64),
            focal,
            princpt,
            debug_dir / f'{frame_id}_mesh_projection.png',
        )

        partial_pts = pointmap[mask]
        if len(partial_pts) > max_partial_points:
            idx = np.random.default_rng(seed).choice(
                len(partial_pts), max_partial_points, replace=False
            )
            partial_pts = partial_pts[idx]
        save_alignment_ply(
            partial_pts.astype(np.float64),
            mesh_world,
            debug_dir / f'{frame_id}_partial_fg_plus_mesh.ply',
        )

    return SmplxAlignResult(
        frame_id=frame_id,
        scale=float(scale),
        rotation=R,
        translation=t,
        num_inliers=num_inliers,
        num_joints=num_valid if align_method == 'joints' else num_corr,
        mesh_world_path=out_ply,
        npz_path=out_npz,
        debug_dir=debug_dir,
        inlier_ratio=inlier_ratio,
        mean_joint_residual=mean_joint_residual,
        mean_dpg_conf=mean_dpg_conf,
        src_centroid=np.asarray(src_centroid, dtype=np.float64),
        align_method=align_method,
        vitpose_artifact_path=vitpose_artifact_path,
        vitpose_overlay_path=vitpose_overlay_path,
    )


class SMPLXMeshAligner:
    """Batch aligner for SMPL-X meshes into DPG world space."""

    def __init__(self,
                 repo_root: str,
                 use_ransac: bool = True,
                 ransac_iters: int = 1000,
                 inlier_thresh: float = 0.05,
                 min_inliers: int = 6,
                 sample_size: int = 4,
                 seed: int = 0,
                 export_debug: bool = True,
                 use_dpg_confidence: bool = True,
                 temporal_refiner: Optional[SmplxSim3TemporalRefiner] = None,
                 align_source: str = 'cam',
                 joint_source: str = 'vitpose',
                 joint_score_threshold: float = 0.05,
                 vitpose_backend: Optional[ViTPoseBackend] = None,
                 vitpose_bbox_source: str = 'processed',
                 vitpose_window_radius: int = 4,
                 vitpose_min_window_samples: int = 1,
                 vitpose_overlay_radius_px: int = 5,
                 vitpose_export_video: bool = True,
                 debug_video_fps: float = 10.0,
                 dense_align: bool = False,
                 dense_min_points: int = 50,
                 dense_max_samples: int = 3000,
                 dense_inlier_thresh: float = 0.05,
                 dense_min_inliers: int = 50,
                 dense_ransac_iters: int = 500,
                 ransac_weighted_sampling: bool = True):
        self.repo_root = str(resolve_repo_root(repo_root))
        self.use_ransac = use_ransac
        self.ransac_iters = ransac_iters
        self.inlier_thresh = inlier_thresh
        self.min_inliers = min_inliers
        self.sample_size = sample_size
        self.seed = seed
        self.export_debug = export_debug
        self.use_dpg_confidence = use_dpg_confidence
        self.temporal_refiner = temporal_refiner
        self.align_source = str(align_source).lower()
        self.joint_source = str(joint_source).lower()
        self.joint_score_threshold = float(joint_score_threshold)
        self.vitpose_backend = vitpose_backend
        self.vitpose_bbox_source = str(vitpose_bbox_source).lower()
        self.vitpose_window_radius = int(vitpose_window_radius)
        self.vitpose_min_window_samples = int(vitpose_min_window_samples)
        self.vitpose_overlay_radius_px = int(vitpose_overlay_radius_px)
        self.vitpose_export_video = bool(vitpose_export_video)
        self.debug_video_fps = float(debug_video_fps)
        self.dense_align = bool(dense_align)
        self.dense_min_points = int(dense_min_points)
        self.dense_max_samples = int(dense_max_samples)
        self.dense_inlier_thresh = float(dense_inlier_thresh)
        self.dense_min_inliers = int(dense_min_inliers)
        self.dense_ransac_iters = int(dense_ransac_iters)
        self.ransac_weighted_sampling = bool(ransac_weighted_sampling)

    @classmethod
    def from_config(cls, config):
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        repo = config.get(
            'stage_1.smplx.repo_root',
            Path(__file__).resolve().parent.parent / 'third_party' / 'SMPLest-X',
        )
        temporal_settings = TemporalSettings.from_config(config)
        temporal_refiner = None
        if temporal_settings.enabled:
            temporal_refiner = SmplxSim3TemporalRefiner.from_config(config)
        joint_source = str(config.get('stage_1.smplx.align.joint_source', 'vitpose')).lower()
        vitpose_backend = None
        vitpose_allow_dense = bool(config.get('stage_1.smplx.align.vitpose.allow_dense_align', False))
        if joint_source == 'vitpose':
            vitpose_backend = ViTPoseBackend.from_config(config)
        dense_align = bool(config.get('stage_1.smplx.align.dense_align', False))
        if joint_source == 'vitpose' and not vitpose_allow_dense:
            dense_align = False
        return cls(
            repo_root=str(repo),
            use_ransac=config.get('stage_1.smplx.align.ransac', True),
            ransac_iters=config.get('stage_1.smplx.align.ransac_iters', 1000),
            inlier_thresh=config.get('stage_1.smplx.align.inlier_thresh', 0.05),
            min_inliers=config.get('stage_1.smplx.align.min_inliers', 6),
            sample_size=config.get('stage_1.smplx.align.sample_size', 4),
            seed=config.get('common.seed', 0),
            export_debug=config.get('stage_1.smplx.align.export_debug', True),
            use_dpg_confidence=config.get('stage_1.smplx.align.use_dpg_confidence', True),
            temporal_refiner=temporal_refiner,
            align_source=config.get('stage_1.smplx.align.source', 'cam'),
            joint_source=joint_source,
            joint_score_threshold=config.get('stage_1.smplx.align.joint_score_threshold', 0.05),
            vitpose_backend=vitpose_backend,
            vitpose_bbox_source=config.get('stage_1.smplx.align.vitpose.bbox_source', 'processed'),
            vitpose_window_radius=config.get('stage_1.smplx.align.vitpose.pointmap_window_radius', 4),
            vitpose_min_window_samples=config.get('stage_1.smplx.align.vitpose.pointmap_min_window_samples', 1),
            vitpose_overlay_radius_px=config.get('stage_1.smplx.align.vitpose.overlay_radius_px', 5),
            vitpose_export_video=config.get('stage_1.smplx.align.vitpose.export_video', True),
            debug_video_fps=config.get('stage_1.rendering.fps', 10),
            dense_align=dense_align,
            dense_min_points=config.get('stage_1.smplx.align.dense_min_points', 50),
            dense_max_samples=config.get('stage_1.smplx.align.dense_max_samples', 3000),
            dense_inlier_thresh=config.get('stage_1.smplx.align.dense_inlier_thresh', 0.05),
            dense_min_inliers=config.get('stage_1.smplx.align.dense_min_inliers', 50),
            dense_ransac_iters=config.get('stage_1.smplx.align.dense_ransac_iters', 500),
            ransac_weighted_sampling=config.get('stage_1.smplx.align.ransac_weighted_sampling', True),
        )

    def _results_to_sim3_records(self, results: List[SmplxAlignResult]) -> List[Sim3FrameRecord]:
        records = []
        for result in results:
            if result.src_centroid is not None:
                src_centroid = np.asarray(result.src_centroid, dtype=np.float64)
            else:
                src_centroid = np.zeros(3, dtype=np.float64)
            records.append(
                Sim3FrameRecord(
                    frame_id=result.frame_id,
                    scale=result.scale,
                    rotation=np.asarray(result.rotation, dtype=np.float64),
                    translation=np.asarray(result.translation, dtype=np.float64),
                    num_inliers=result.num_inliers,
                    num_joints=result.num_joints,
                    inlier_ratio=result.inlier_ratio,
                    mean_joint_residual=result.mean_joint_residual,
                    mean_dpg_conf=result.mean_dpg_conf,
                    src_centroid=src_centroid,
                )
            )
        return records

    def align_all_frames(self, data_dir: str, num_frames: Optional[int] = None) -> List[SmplxAlignResult]:
        prepared = resolve_data_dir(data_dir)
        frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
        fitted_ids = [
            fid for fid in frame_ids
            if (prepared / fid / 'smplx' / f'{fid}_smplx.npz').is_file()
        ]
        results: List[SmplxAlignResult] = []
        failures: List[str] = []

        if not fitted_ids:
            raise RuntimeError(
                'No SMPL-X fittings found. Run SMPLest-X estimation before alignment.'
            )

        print('=' * 80)
        print('Step 1.2b: SMPL-X mesh alignment (joint RANSAC Umeyama -> world)')
        print('=' * 80)
        print(f'  Directory: {prepared}')
        print(f'  Scene frames: {len(frame_ids)}')
        print(f'  SMPL-X fits:  {len(fitted_ids)}')
        if self.temporal_refiner is not None:
            print(f'  Temporal refine: {self.temporal_refiner.settings.summary()}')
        print(f'  Align source: {self.align_source}')
        print(f'  Joint source: {self.joint_source}')
        if self.dense_align:
            print(f'  Dense align: on (min_points={self.dense_min_points})')
        else:
            print('  Dense align: off')
        print('=' * 80)

        for frame_id in frame_ids:
            if frame_id not in fitted_ids:
                continue
            try:
                result = align_frame(
                    str(prepared),
                    frame_id,
                    self.repo_root,
                    use_ransac=self.use_ransac,
                    ransac_iters=self.ransac_iters,
                    inlier_thresh=self.inlier_thresh,
                    min_inliers=self.min_inliers,
                    sample_size=self.sample_size,
                    seed=self.seed,
                    export_debug=self.export_debug,
                    use_dpg_confidence=self.use_dpg_confidence,
                    align_source=self.align_source,
                    joint_source=self.joint_source,
                    joint_score_threshold=self.joint_score_threshold,
                    vitpose_backend=self.vitpose_backend,
                    vitpose_bbox_source=self.vitpose_bbox_source,
                    vitpose_window_radius=self.vitpose_window_radius,
                    vitpose_min_window_samples=self.vitpose_min_window_samples,
                    vitpose_overlay_radius_px=self.vitpose_overlay_radius_px,
                    dense_align=self.dense_align,
                    dense_min_points=self.dense_min_points,
                    dense_max_samples=self.dense_max_samples,
                    dense_inlier_thresh=self.dense_inlier_thresh,
                    dense_min_inliers=self.dense_min_inliers,
                    dense_ransac_iters=self.dense_ransac_iters,
                    ransac_weighted_sampling=self.ransac_weighted_sampling,
                )
                results.append(result)
                print(
                    f'  [{frame_id}] inliers={result.num_inliers}/{result.num_joints} '
                    f'method={result.align_method} scale={result.scale:.4f} '
                    f'residual={result.mean_joint_residual:.4f} '
                    f'-> {result.mesh_world_path.name}'
                )
            except Exception as exc:
                failures.append(f'{frame_id}: {exc}')
                print(f'  [{frame_id}] FAILED: {exc}')

        print('=' * 80)
        print(f'  Aligned: {len(results)}/{len(fitted_ids)} fitted frame(s) '
              f'({len(frame_ids)} scene frames total)')
        if failures:
            print(f'  Alignment failures: {len(failures)}')
            for msg in failures[:10]:
                print(f'    - {msg}')
        print('=' * 80)

        if not results:
            raise RuntimeError('SMPL-X alignment failed for all frames.')

        if self.export_debug and self.joint_source == 'vitpose' and self.vitpose_export_video:
            debug_video = export_vitpose_debug_video(
                prepared,
                [result.frame_id for result in results],
                fps=self.debug_video_fps,
            )
            if debug_video is not None:
                print(f'  ViTPose debug video: {debug_video}')

        records = self._results_to_sim3_records(results)
        if self.export_debug:
            debug_dir = export_pass1_sim3_trajectory(str(prepared), records)
            print(f'  Pass-1 Sim(3) trajectory: {debug_dir / "sim3_trajectory.png"}')

        if self.temporal_refiner is not None:
            raw_stats = sim3_parameter_std(records)
            raw_disp_std = world_mesh_displacement_std(
                str(prepared), [result.frame_id for result in results]
            )

            print('\n' + '=' * 80)
            print('Pass 2: Temporal Sim(3) refinement')
            print('=' * 80)
            refine_result = self.temporal_refiner.refine(
                records, data_dir=str(prepared),
            )
            self.temporal_refiner.apply_to_scene(str(prepared), self.repo_root, refine_result)

            refined_stats = sim3_parameter_std(refine_result.frame_records)
            refined_disp_std = world_mesh_displacement_std(
                str(prepared), [rec.frame_id for rec in refine_result.frame_records]
            )
            print(
                f'  Mode: {refine_result.mode} | '
                f'global scale={refine_result.global_scale:.4f} | '
                f'outliers={refine_result.num_outliers}/{refine_result.num_frames}'
            )
            print(
                f'  Sim3 std (raw -> refined): '
                f'scale {raw_stats["scale_std"]:.5f}->{refined_stats["scale_std"]:.5f}, '
                f'||t|| {raw_stats["translation_norm_std"]:.5f}->'
                f'{refined_stats["translation_norm_std"]:.5f}, '
                f'rot_step {raw_stats["rotation_step_std_deg"]:.3f}->'
                f'{refined_stats["rotation_step_std_deg"]:.3f} deg'
            )
            print(
                f'  World mesh displacement std (raw -> refined): '
                f'{raw_disp_std:.6f} -> {refined_disp_std:.6f}'
            )
            if refine_result.num_outliers > 0:
                outlier_ids = [
                    rec.frame_id for rec in refine_result.frame_records if rec.is_outlier
                ]
                print(f'  Outlier frames: {", ".join(outlier_ids[:12])}')
            print('=' * 80)

        return results
