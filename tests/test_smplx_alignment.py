"""Unit tests for SMPL-X joint alignment (RANSAC Umeyama)."""

from pathlib import Path

import numpy as np
import pytest

from core.sim3 import (
    _umeyama_sample_is_degenerate,
    apply_similarity_transform,
    ransac_umeyama,
)
from core.smplx_alignment import (
    _collect_dense_correspondences,
    _collect_joint_correspondences,
    _collect_vitpose_joint_correspondences,
    estimate_sim3_from_joints,
    estimate_sim3_hybrid,
    estimate_translation_given_sim3,
    save_vitpose_artifact,
)
from core.smplx_coords import (
    BODY_JOINT_INDICES,
    REGRESSOR_BODY_JOINT_INDICES,
    body_joint_indices_for_joints,
    lookup_pointmap_around_pixels,
    map_vitpose_coco17_to_body13,
)
from core.vitpose_backend import ViTPoseDetection
from core.smplx_align_source import compute_joints_from_mesh


def _make_correspondences(n: int, noise: float = 0.0, outliers: int = 0, seed: int = 0):
    rng = np.random.default_rng(seed)
    src = rng.normal(size=(n, 3))
    scale = 1.7
    R = np.array([
        [0.36, -0.48, 0.80],
        [0.80, 0.60, 0.00],
        [-0.48, 0.64, 0.60],
    ], dtype=np.float64)
    t = np.array([0.2, -0.5, 1.1], dtype=np.float64)
    tgt = apply_similarity_transform(src, scale, R, t)
    if noise > 0:
        tgt += rng.normal(scale=noise, size=tgt.shape)

    valid = np.ones(n, dtype=bool)
    if outliers > 0:
        out_idx = rng.choice(n, outliers, replace=False)
        tgt[out_idx] += rng.normal(scale=0.5, size=(outliers, 3))
    return src, tgt, valid, scale, R, t


def test_estimate_sim3_recovers_known_transform():
    src, tgt, valid, true_scale, true_R, true_t = _make_correspondences(13, seed=1)
    scale, R, t, inliers = estimate_sim3_from_joints(
        src, tgt, valid,
        use_ransac=False,
        inlier_thresh=0.05,
    )
    recovered = apply_similarity_transform(src, scale, R, t)
    err = np.linalg.norm(recovered - tgt, axis=1).max()
    assert err < 1e-5
    assert abs(scale - true_scale) < 1e-4
    assert inliers.all()


def test_ransac_rejects_outliers():
    src, tgt, valid, _, _, _ = _make_correspondences(13, outliers=3, seed=2)
    scale, R, t, inliers = estimate_sim3_from_joints(
        src, tgt, valid,
        use_ransac=True,
        ransac_iters=2000,
        inlier_thresh=0.08,
        min_inliers=6,
        sample_size=4,
        seed=2,
    )
    recovered = apply_similarity_transform(src[inliers], scale, R, t)
    err = np.linalg.norm(recovered - tgt[inliers], axis=1).max()
    assert err < 0.1
    assert inliers.sum() >= 6


def test_too_few_valid_raises():
    src = np.zeros((13, 3))
    tgt = np.ones((13, 3))
    valid = np.zeros(13, dtype=bool)
    valid[:2] = True
    with pytest.raises(ValueError, match='at least 3'):
        estimate_sim3_from_joints(src, tgt, valid)


def test_body_joint_indices_for_smplest_vs_regressor():
    assert np.array_equal(body_joint_indices_for_joints(np.zeros((137, 3))), BODY_JOINT_INDICES)
    assert np.array_equal(body_joint_indices_for_joints(np.zeros((55, 3))), REGRESSOR_BODY_JOINT_INDICES)
    # 137 index 8 = L_Shoulder; regressor index 8 = R_Ankle (must differ)
    assert BODY_JOINT_INDICES[7] != REGRESSOR_BODY_JOINT_INDICES[7]


def test_regressor_joints_hit_foreground_mask():
    """Mesh-regressed 55-joint layout should not use SMPLest-137 index semantics."""
    h, w = 480, 832
    mask = np.zeros((h, w), dtype=bool)
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 3, 2 * w // 3
    mask[y0:y1, x0:x1] = True

    pointmap = np.zeros((h, w, 3), dtype=np.float64)
    pointmap[mask] = np.array([0.0, 0.5, 2.0])

    regressor = np.zeros((55, 8), dtype=np.float64)
    # Place pelvis (idx 0) and L_Shoulder (idx 16) at known camera coords
    mesh = np.zeros((8, 3), dtype=np.float64)
    mesh[0] = [0.0, 0.0, 2.0]
    mesh[1] = [-0.2, -0.3, 2.0]
    regressor[0, 0] = 1.0
    regressor[16, 1] = 1.0
    regressor[4, 2] = 1.0
    regressor[5, 3] = 1.0
    regressor[7, 4] = 1.0
    regressor[8, 5] = 1.0
    regressor[17, 6] = 1.0
    regressor[18, 7] = 1.0
    mesh[2] = [-0.1, 0.4, 2.0]
    mesh[3] = [0.1, 0.4, 2.0]
    mesh[4] = [-0.15, 0.8, 2.0]
    mesh[5] = [0.15, 0.8, 2.0]
    mesh[6] = [0.2, 0.5, 2.0]
    mesh[7] = [0.3, 0.5, 2.0]
    regressor[1, 2] = 1.0
    regressor[2, 3] = 1.0
    regressor[20, 6] = 1.0
    regressor[21, 7] = 1.0
    regressor[19, 7] = 1.0

    joints = compute_joints_from_mesh(mesh.astype(np.float32), regressor)
    smplx = {
        'joints_cam': joints,
        'mesh_cam': mesh.astype(np.float32),
        'focal': np.array([500.0, 500.0], dtype=np.float32),
        'princpt': np.array([w / 2.0, h / 2.0], dtype=np.float32),
    }
    _, _, valid, _, body_idx, _ = _collect_joint_correspondences(
        joints, joints, smplx, pointmap, mask, (h, w)
    )
    assert np.array_equal(body_idx, REGRESSOR_BODY_JOINT_INDICES)
    assert valid.sum() >= 3


def test_dense_correspondences_sample_foreground_vertices():
    h, w = 120, 160
    mask = np.zeros((h, w), dtype=bool)
    mask[40:80, 50:110] = True
    pointmap = np.zeros((h, w, 3), dtype=np.float64)
    pointmap[mask] = np.array([0.1, 0.2, 2.0])

    mesh = np.zeros((20, 3), dtype=np.float64)
    mesh[:, 2] = 2.0
    mesh[:, 0] = np.linspace(-0.2, 0.2, 20)
    mesh[:, 1] = np.linspace(-0.3, 0.3, 20)
    smplx = {
        'mesh_cam': mesh.astype(np.float32),
        'focal': np.array([200.0, 200.0], dtype=np.float32),
        'princpt': np.array([w / 2.0, h / 2.0], dtype=np.float32),
    }
    src, tgt, conf = _collect_dense_correspondences(
        mesh, smplx, pointmap, mask, (h, w), max_samples=100, seed=0
    )
    assert len(src) >= 5
    assert src.shape == tgt.shape
    assert len(conf) == len(src)


def test_hybrid_prefers_lower_residual_dense():
    src_j, tgt_j, valid, true_scale, true_R, true_t = _make_correspondences(13, outliers=4, seed=3)
    dense_src = np.random.default_rng(1).normal(size=(200, 3))
    dense_tgt = apply_similarity_transform(dense_src, true_scale, true_R, true_t)

    scale, R, t, method, _, _, _, _ = estimate_sim3_hybrid(
        src_joints=src_j,
        tgt_joints=tgt_j,
        joint_valid=valid,
        joint_weights=None,
        dense_src=dense_src,
        dense_tgt=dense_tgt,
        dense_conf=None,
        use_ransac=True,
        ransac_iters=500,
        inlier_thresh=0.08,
        min_inliers=6,
        sample_size=4,
        dense_min_points=50,
        dense_ransac_iters=300,
        dense_inlier_thresh=0.08,
        dense_min_inliers=50,
        seed=3,
        dense_align=True,
    )
    recovered_dense = apply_similarity_transform(dense_src, scale, R, t)
    assert np.linalg.norm(recovered_dense - dense_tgt, axis=1).mean() < 0.15
    assert method in ('joints', 'dense')


def test_estimate_translation_given_sim3_recovers_known_translation():
    src, tgt, _, true_scale, true_R, true_t = _make_correspondences(50, noise=0.002, seed=4)
    translation, inliers, residual = estimate_translation_given_sim3(
        src, tgt, true_scale, true_R, inlier_thresh=0.05
    )
    assert np.linalg.norm(translation - true_t) == pytest.approx(0.0, abs=0.05)
    assert inliers.sum() >= 40
    assert residual < 0.05


def test_map_vitpose_coco17_to_body13_synthesizes_pelvis():
    keypoints = np.zeros((17, 2), dtype=np.float64)
    scores = np.zeros(17, dtype=np.float64)
    keypoints[11] = [10.0, 30.0]
    keypoints[12] = [14.0, 34.0]
    keypoints[5] = [9.0, 20.0]
    keypoints[6] = [15.0, 21.0]
    scores[[5, 6, 11, 12]] = 0.9

    mapped_xy, mapped_scores, mapped_valid = map_vitpose_coco17_to_body13(
        keypoints,
        scores,
        score_threshold=0.2,
    )
    assert mapped_valid[0]
    assert np.allclose(mapped_xy[0], [12.0, 32.0])
    assert mapped_scores[0] == pytest.approx(0.9)
    assert np.allclose(mapped_xy[1], keypoints[11])
    assert np.allclose(mapped_xy[2], keypoints[12])
    assert np.allclose(mapped_xy[7], keypoints[5])
    assert np.allclose(mapped_xy[8], keypoints[6])


def test_lookup_pointmap_around_pixels_uses_local_window():
    h, w = 12, 12
    mask = np.zeros((h, w), dtype=bool)
    pointmap = np.zeros((h, w, 3), dtype=np.float64)
    confidence = np.zeros((h, w), dtype=np.float64)
    support = [(5, 5, [0.0, 0.0, 2.0], 0.2), (5, 6, [2.0, 0.0, 2.0], 1.0), (6, 5, [1.0, 1.0, 2.0], 0.4)]
    for y, x, point, conf in support:
        mask[y, x] = True
        pointmap[y, x] = np.array(point)
        confidence[y, x] = conf

    points, valid, confs, counts = lookup_pointmap_around_pixels(
        pointmap,
        mask,
        np.array([[5.4, 5.1]], dtype=np.float64),
        (h, w),
        confidence=confidence,
        window_radius=1,
        min_window_samples=1,
    )
    assert valid[0]
    assert counts[0] == 3
    # Higher-confidence support near (6,5) should pull x positive.
    assert points[0, 0] > 0.8
    assert confs[0] > 0.4


def test_collect_vitpose_joint_correspondences_synthesizes_pelvis_world():
    h, w = 32, 32
    pointmap = np.zeros((h, w, 3), dtype=np.float64)
    mask = np.zeros((h, w), dtype=bool)
    confidence = np.zeros((h, w), dtype=np.float64)

    coords = {
        11: (10, 18), 12: (14, 18), 13: (10, 22), 14: (14, 22),
        15: (10, 26), 16: (14, 26), 5: (10, 10), 6: (14, 10),
        7: (9, 13), 8: (15, 13), 9: (8, 16), 10: (16, 16),
    }
    world = {}
    for idx, (x, y) in coords.items():
        mask[y, x] = True
        point = np.array([float(x) / 10.0, float(y) / 10.0, 2.0], dtype=np.float64)
        pointmap[y, x] = point
        confidence[y, x] = 0.8
        world[idx] = point

    keypoints_xy = np.zeros((17, 2), dtype=np.float32)
    keypoint_scores = np.zeros(17, dtype=np.float32)
    for idx, (x, y) in coords.items():
        keypoints_xy[idx] = [x, y]
        keypoint_scores[idx] = 0.9
    detection = ViTPoseDetection(
        keypoints_xy=keypoints_xy,
        keypoint_scores=keypoint_scores,
        keypoint_names=np.array([str(i) for i in range(17)], dtype=object),
        bbox_xywh=np.array([0, 0, 20, 28], dtype=np.float32),
        bbox_source='processed',
        config_path=Path('/tmp/config.py'),
        checkpoint_path=Path('/tmp/ckpt.pth'),
    )

    joints_sim3 = np.zeros((137, 3), dtype=np.float64)
    joints_sim3[BODY_JOINT_INDICES] = np.array([
        [0.0, 0.0, 2.0],
        [0.1, 0.0, 2.0],
        [-0.1, 0.0, 2.0],
        [0.1, 0.2, 2.0],
        [-0.1, 0.2, 2.0],
        [0.1, 0.4, 2.0],
        [-0.1, 0.4, 2.0],
        [0.2, -0.2, 2.0],
        [-0.2, -0.2, 2.0],
        [0.25, -0.1, 2.0],
        [-0.25, -0.1, 2.0],
        [0.3, 0.0, 2.0],
        [-0.3, 0.0, 2.0],
    ])

    (
        src_joints,
        tgt_joints,
        valid,
        joint_names,
        body_idx,
        joint_conf,
        joint_weights,
        mapped_pixels,
        mapped_scores,
        mapped_valid_2d,
        world_valid,
        sample_counts,
    ) = _collect_vitpose_joint_correspondences(
        joints_sim3,
        detection,
        pointmap,
        mask,
        (h, w),
        confidence=confidence,
        score_threshold=0.2,
        window_radius=0,
        min_window_samples=1,
    )
    assert src_joints.shape == (13, 3)
    assert np.array_equal(body_idx, BODY_JOINT_INDICES)
    assert np.array_equal(joint_names[:3], np.array(['Pelvis', 'L_Hip', 'R_Hip']))
    assert mapped_valid_2d[0]
    assert world_valid[0]
    expected_pelvis = 0.5 * (world[11] + world[12])
    assert np.allclose(tgt_joints[0], expected_pelvis)
    assert valid.sum() >= 12
    assert joint_conf[0] > 0.0
    assert joint_weights[0] > 0.0
    assert sample_counts[0] >= 2


def test_umeyama_sample_degenerate_detection():
    degenerate = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    nondegenerate = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert _umeyama_sample_is_degenerate(degenerate)
    assert not _umeyama_sample_is_degenerate(nondegenerate)


def test_ransac_umeyama_prefers_weighted_consensus():
    src = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
        [2.0, 2.0, 0.0],
    ], dtype=np.float64)
    true_scale = 1.5
    true_R = np.eye(3, dtype=np.float64)
    true_t = np.array([0.2, -0.3, 0.5], dtype=np.float64)
    alt_scale = 0.8
    alt_R = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    alt_t = np.array([-0.4, 0.1, 0.2], dtype=np.float64)
    tgt = np.vstack([
        apply_similarity_transform(src[:4], true_scale, true_R, true_t),
        apply_similarity_transform(src[4:], alt_scale, alt_R, alt_t),
    ])
    weights = np.array([5.0, 5.0, 5.0, 5.0, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)

    scale, R, t, inliers = ransac_umeyama(
        src,
        tgt,
        weights=weights,
        n_iters=4000,
        inlier_thresh=1e-4,
        min_inliers=4,
        sample_size=4,
        seed=7,
        weighted_sampling=True,
    )
    pred = apply_similarity_transform(src, scale, R, t)
    err_true = np.linalg.norm(pred[:4] - tgt[:4], axis=1).mean()
    err_alt = np.linalg.norm(pred[4:] - tgt[4:], axis=1).mean()
    assert err_true < 1e-4
    assert err_alt > 0.1
    assert inliers[:4].all()


def test_ransac_weighted_sampling_beats_uniform_on_adversarial_joint():
    src = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [5.0, 5.0, 5.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
        [2.0, 2.0, 0.0],
    ], dtype=np.float64)
    true_scale = 1.5
    true_R = np.eye(3, dtype=np.float64)
    true_t = np.array([0.2, -0.3, 0.5], dtype=np.float64)
    tgt = apply_similarity_transform(src[:4], true_scale, true_R, true_t)
    tgt = np.vstack([tgt, src[4:]])
    weights = np.array([5.0, 5.0, 5.0, 5.0, 0.01, 0.01, 0.01, 0.01], dtype=np.float64)

    weighted_scale, weighted_R, weighted_t, weighted_inliers = ransac_umeyama(
        src, tgt, weights=weights, n_iters=2000, inlier_thresh=0.05,
        min_inliers=4, sample_size=4, seed=42, weighted_sampling=True,
    )
    uniform_scale, uniform_R, uniform_t, uniform_inliers = ransac_umeyama(
        src, tgt, weights=weights, n_iters=2000, inlier_thresh=0.05,
        min_inliers=4, sample_size=4, seed=42, weighted_sampling=False,
    )
    weighted_pred = apply_similarity_transform(src[:4], weighted_scale, weighted_R, weighted_t)
    uniform_pred = apply_similarity_transform(src[:4], uniform_scale, uniform_R, uniform_t)
    weighted_err = np.linalg.norm(weighted_pred - tgt[:4], axis=1).mean()
    uniform_err = np.linalg.norm(uniform_pred - tgt[:4], axis=1).mean()
    assert weighted_err < 1e-3
    assert weighted_inliers[:4].all()
    assert weighted_err <= uniform_err + 1e-12


def test_save_vitpose_artifact_schema(tmp_path: Path):
    detection = ViTPoseDetection(
        keypoints_xy=np.zeros((17, 2), dtype=np.float32),
        keypoint_scores=np.ones(17, dtype=np.float32) * 0.9,
        keypoint_names=np.array([str(i) for i in range(17)], dtype=object),
        bbox_xywh=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        bbox_source='processed',
        config_path=tmp_path / 'config.py',
        checkpoint_path=tmp_path / 'checkpoint.pth',
    )
    out_path = save_vitpose_artifact(
        tmp_path / 'frame_vitpose_joints.npz',
        detection=detection,
        mapped_pixels=np.zeros((13, 2), dtype=np.float32),
        mapped_scores=np.ones(13, dtype=np.float32),
        mapped_valid_2d=np.ones(13, dtype=bool),
        world_joints=np.zeros((13, 3), dtype=np.float32),
        world_valid=np.ones(13, dtype=bool),
        dpg_confidence=np.ones(13, dtype=np.float32) * 0.5,
        sample_counts=np.ones(13, dtype=np.int32),
        joint_names=np.array([f'joint_{i}' for i in range(13)], dtype=object),
        alignment_inliers=np.ones(13, dtype=bool),
        joint_weights=np.ones(13, dtype=np.float32) * 0.45,
    )
    data = np.load(out_path, allow_pickle=True)
    assert set(data.files) >= {
        'raw_keypoints_xy',
        'raw_keypoint_scores',
        'mapped_keypoints_xy',
        'mapped_world_joints',
        'mapped_world_valid',
        'mapped_dpg_confidence',
        'alignment_inliers',
        'alignment_joint_weights',
        'bbox_xywh',
        'bbox_source',
        'config_path',
        'checkpoint_path',
    }
    assert data['mapped_world_joints'].shape == (13, 3)
    assert data['alignment_joint_weights'].shape == (13,)
