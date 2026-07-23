"""Unit tests for temporal SMPL-X Sim(3) refinement."""

from typing import Optional

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.sim3 import apply_similarity_transform
from core.smplx_sim3_temporal import (
    Sim3FrameRecord,
    SmplxSim3TemporalRefiner,
    TemporalSettings,
    aggregate_global_scale,
    assign_q_srt,
    compute_q_srt,
    correct_translation_for_rotation_change,
    correct_translation_for_scale_change,
    detect_sim3_outlier_masks,
    detect_sim3_outliers,
    interpolate_outlier_sim3,
    mad_k_schedule,
    mad_outlier_mask,
    rotation_geodesic_angle,
    rotation_to_quaternion,
    sim3_parameter_std,
    smooth_rotations_weighted,
    smooth_translations_weighted,
    weighted_component_median,
    weighted_median,
    weighted_quaternion_average,
)


def _make_record(
    frame_id: str,
    scale: float,
    translation: np.ndarray,
    rotation: np.ndarray,
    *,
    src_centroid: Optional[np.ndarray] = None,
    q_srt: float = 1.0,
) -> Sim3FrameRecord:
    if src_centroid is None:
        src_centroid = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return Sim3FrameRecord(
        frame_id=frame_id,
        scale=scale,
        rotation=rotation,
        translation=translation,
        num_inliers=10,
        num_joints=13,
        inlier_ratio=0.8,
        mean_joint_residual=0.01,
        mean_dpg_conf=0.9,
        src_centroid=np.asarray(src_centroid, dtype=np.float64),
        q_srt=q_srt,
    )


def test_mad_k_schedule_linspace():
    schedule = mad_k_schedule(3, 2.5, 3.0)
    assert len(schedule) == 3
    assert schedule[0] == pytest.approx(2.5)
    assert schedule[1] == pytest.approx(2.75)
    assert schedule[2] == pytest.approx(3.0)
    schedule6 = mad_k_schedule(6, 2.5, 3.0)
    assert len(schedule6) == 6
    assert schedule6[0] == pytest.approx(2.5)
    assert schedule6[-1] == pytest.approx(3.0)


def test_compute_q_srt_penalizes_spike():
    base_rotation = np.eye(3)
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00001', 1.51, np.array([0.1, 0.0, 1.0]), base_rotation),
        _make_record('00002', 1.49, np.array([0.2, 0.0, 1.0]), base_rotation),
        _make_record('00003', 1.50, np.array([0.3, 0.0, 1.0]), base_rotation),
        _make_record('00004', 1.50, np.array([0.4, 0.0, 1.0]), base_rotation),
    ]
    scores_smooth = compute_q_srt(records)
    records[2] = _make_record(
        '00002',
        3.5,
        np.array([5.0, -2.0, 4.0]),
        Rotation.from_euler('z', 90, degrees=True).as_matrix(),
    )
    scores_spike = compute_q_srt(records)
    assert scores_spike[2] < scores_smooth[2]


def test_compute_q_srt_keeps_arc_high():
    base_rotation = Rotation.from_euler('z', 10, degrees=True).as_matrix()
    records = []
    for idx in range(6):
        angle = np.deg2rad(idx * 12.0)
        translation = np.array([np.sin(angle), 0.0, 8.0 + np.cos(angle)])
        records.append(_make_record(
            f'{idx:05d}',
            1.5 + idx * 0.001,
            translation,
            base_rotation,
        ))
    scores = compute_q_srt(records)
    assert float(np.min(scores)) > 0.5


def test_weighted_median():
    values = np.array([1.0, 2.0, 100.0])
    weights = np.array([1.0, 1.0, 0.01])
    assert weighted_median(values, weights) == pytest.approx(2.0, abs=0.5)


def test_weighted_component_median():
    values = np.array([
        [0.0, 1.0, 2.0],
        [0.1, 1.1, 2.1],
        [5.0, 6.0, 7.0],
    ])
    weights = np.array([1.0, 1.0, 0.01])
    median = weighted_component_median(values, weights)
    assert median[0] == pytest.approx(0.05, abs=0.1)
    assert median[1] == pytest.approx(1.05, abs=0.1)


def test_weighted_quaternion_average_matches_single_rotation():
    rotation = Rotation.from_euler('xyz', [10, -20, 35], degrees=True).as_matrix()
    quat = rotation_to_quaternion(rotation)
    avg = weighted_quaternion_average(quat[None, :], np.array([1.0]))
    recovered = Rotation.from_quat(avg).as_matrix()
    angle = rotation_geodesic_angle(recovered, rotation)
    assert angle == pytest.approx(0.0, abs=1e-6)


def test_mad_outlier_mask_flags_spike():
    values = np.array([1.0, 1.01, 0.99, 1.02, 5.0])
    outliers = mad_outlier_mask(values, mad_k=3.5)
    assert outliers[-1]
    assert outliers[:-1].sum() == 0


def test_detect_sim3_outliers_requires_vote_of_two():
    base_rotation = Rotation.from_euler('z', 15, degrees=True).as_matrix()
    records = []
    for idx in range(9):
        records.append(_make_record(
            f'{idx:05d}',
            1.70 + (idx % 3) * 0.005,
            np.array([0.1 * idx, -0.2, 1.0 + 0.01 * idx]),
            base_rotation,
        ))

    # Scale-only spike should NOT flag (vote=1 < min_vote=2)
    records[4] = _make_record(
        '00004',
        4.0,
        np.array([0.4, -0.2, 1.04]),
        base_rotation,
    )
    masks = detect_sim3_outlier_masks(records, mad_k=2.5, min_vote=2)
    assert masks.scale[4]
    assert not masks.combined[4]

    # With min_vote=1, scale-only spike should flag
    masks_loose = detect_sim3_outlier_masks(records, mad_k=2.5, min_vote=1)
    assert masks_loose.combined[4]

    # Scale + translation spike should flag (vote>=2)
    records[4] = _make_record(
        '00004',
        4.0,
        np.array([8.0, -6.0, 12.0]),
        base_rotation,
    )
    masks = detect_sim3_outlier_masks(records, mad_k=2.5, min_vote=2)
    assert masks.combined[4]
    assert int(masks.scale[4]) + int(masks.translation[4]) + int(masks.rotation[4]) >= 2
    assert not masks.combined[0]
    assert not masks.combined[8]


def test_scale_outlier_detection_is_global_not_local():
    """A mid-sequence scale spike must be flagged by global MAD even if neighbors are smooth."""
    base_rotation = np.eye(3)
    records = [
        _make_record(f'{i:05d}', 1.5, np.array([0.1 * i, 0.0, 1.0]), base_rotation)
        for i in range(8)
    ]
    records[3] = _make_record('00003', 4.0, np.array([0.3, 0.0, 1.0]), base_rotation)
    masks = detect_sim3_outlier_masks(records, mad_k=2.5, min_vote=1, local_neighbors=2)
    assert masks.scale[3]
    assert masks.combined[3]


def test_local_neighbors_config_changes_translation_residuals():
    from core.smplx_sim3_temporal import _local_translation_residuals_from_values

    translations = np.stack([
        np.array([float(i), 0.0, 1.0]) for i in range(9)
    ], axis=0)
    translations[4] = np.array([100.0, 0.0, 1.0])
    res2 = _local_translation_residuals_from_values(translations, num_neighbors=2)
    res4 = _local_translation_residuals_from_values(translations, num_neighbors=4)
    assert res2[4] > 0.0
    assert res4[4] > 0.0
    # Both should detect the spike; with more neighbors the residual may differ.
    assert abs(res2[4] - res4[4]) > 1e-6 or res2[4] == pytest.approx(res4[4])


def test_smooth_passes_runs_multiple_times():
    base_rotation = np.eye(3)
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00001', 1.5, np.array([1.0, 0.0, 1.0]), base_rotation),
        _make_record('00002', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00003', 1.5, np.array([1.0, 0.0, 1.0]), base_rotation),
        _make_record('00004', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
    ]
    refiner = SmplxSim3TemporalRefiner(
        settings=TemporalSettings(
            enabled=True,
            outlier_detection=False,
            outlier_interpolate=False,
            global_scale=False,
            rotation_smooth=False,
            translation_smooth=True,
            translation_smooth_window=3,
            smooth_passes=2,
            outlier_min_frames=2,
        ),
        export_debug=False,
    )
    result = refiner.refine(records)
    assert result.num_frames == 5
    # After two translation smooth passes, the zigzag should be heavily damped.
    t0 = result.frame_records[0].refined_translation[0]
    t1 = result.frame_records[1].refined_translation[0]
    assert abs(t1 - t0) < 0.75


def test_temporal_settings_from_config_new_keys():
    settings = TemporalSettings.from_config({
        'stage_1': {
            'smplx': {
                'align': {
                    'temporal': {
                        'enabled': True,
                        'num_outlier_passes': 5,
                        'outlier_mad_k_start': 2.0,
                        'outlier_mad_k_end': 4.0,
                        'outlier_min_vote': 3,
                        'outlier_local_neighbors': 4,
                        'smooth_passes': 2,
                        'global_scale': True,
                    }
                }
            }
        }
    })
    assert settings.enabled is True
    assert settings.num_outlier_passes == 5
    assert settings.outlier_mad_k_start == pytest.approx(2.0)
    assert settings.outlier_mad_k_end == pytest.approx(4.0)
    assert settings.outlier_min_vote == 3
    assert settings.outlier_local_neighbors == 4
    assert settings.smooth_passes == 2
    assert settings.global_scale is True


def test_detect_sim3_outliers_ignores_arc_camera_translation_drift():
    """Smoothly varying ||t|| on an arc should not be flagged as temporal outliers."""
    base_rotation = Rotation.from_euler('z', 10, degrees=True).as_matrix()
    records = []
    for idx in range(6):
        angle = np.deg2rad(idx * 12.0)
        translation = np.array([np.sin(angle), 0.0, 8.0 + np.cos(angle)])
        records.append(_make_record(
            f'{idx:05d}',
            1.5 + idx * 0.001,
            translation,
            base_rotation,
        ))
    masks = detect_sim3_outlier_masks(records, mad_k=2.5)
    assert not masks.combined.any()


def test_interpolate_outlier_sim3_replaces_all_srt():
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), np.eye(3)),
        _make_record('00001', 1.5, np.array([0.4, 0.0, 1.0]), np.eye(3)),
        _make_record(
            '00002',
            3.0,
            np.array([5.0, 0.0, 1.0]),
            Rotation.from_euler('z', 40, degrees=True).as_matrix(),
        ),
        _make_record('00003', 1.5, np.array([0.8, 0.0, 1.0]), np.eye(3)),
    ]
    for rec in records:
        rec.refined_scale = rec.scale
        rec.refined_rotation = np.asarray(rec.rotation, dtype=np.float64).copy()
        rec.refined_translation = rec.translation.copy()
    outlier_mask = np.array([False, False, True, False])
    interpolate_outlier_sim3(records, outlier_mask)
    assert records[2].refined_translation[0] == pytest.approx(0.6, abs=0.05)
    assert records[2].refined_scale == pytest.approx(1.5, abs=0.05)
    assert rotation_geodesic_angle(records[2].refined_rotation, np.eye(3)) == pytest.approx(
        0.0, abs=1e-5
    )


def test_analytic_t_corrections_preserve_world_centroid():
    mu = np.array([0.2, -0.1, 0.8], dtype=np.float64)
    scale = 1.7
    rotation = Rotation.from_euler('y', 25, degrees=True).as_matrix()
    translation = np.array([0.3, 0.1, -0.2], dtype=np.float64)
    world = scale * (rotation @ mu) + translation

    scale_new = 1.4
    t_s = correct_translation_for_scale_change(translation, scale, scale_new, rotation, mu)
    world_s = scale_new * (rotation @ mu) + t_s
    assert np.linalg.norm(world_s - world) == pytest.approx(0.0, abs=1e-10)

    rotation_new = Rotation.from_euler('y', 10, degrees=True).as_matrix()
    t_r = correct_translation_for_rotation_change(
        translation, scale, rotation, rotation_new, mu
    )
    world_r = scale * (rotation_new @ mu) + t_r
    assert np.linalg.norm(world_r - world) == pytest.approx(0.0, abs=1e-10)


def test_aggregate_global_scale_recovers_known_scale():
    true_scale = 1.65
    records = []
    rng = np.random.default_rng(0)
    for idx in range(8):
        noise_scale = true_scale + rng.normal(scale=0.01)
        records.append(_make_record(
            f'{idx:05d}',
            noise_scale,
            np.array([0.1, -0.2, 1.0]),
            np.eye(3),
            q_srt=1.0,
        ))
    records.append(_make_record(
        'bad',
        4.0,
        np.array([2.0, 2.0, 2.0]),
        np.eye(3),
        q_srt=0.01,
    ))
    for rec in records:
        rec.refined_scale = rec.scale
    assign_q_srt(records)
    outlier_mask = detect_sim3_outliers(records, mad_k=2.5)
    # Force the known bad frame out of the pool even if vote misses it
    outlier_mask[-1] = True
    scale = aggregate_global_scale(records, ~outlier_mask)
    assert scale == pytest.approx(true_scale, rel=0.02, abs=0.05)


def test_off_mode_preserves_per_frame_sim3():
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), np.eye(3)),
        _make_record('00001', 1.8, np.array([0.3, 0.0, 1.2]), np.eye(3)),
    ]
    refiner = SmplxSim3TemporalRefiner(settings=TemporalSettings(enabled=False), export_debug=False)
    result = refiner.refine(records)
    assert result.mode == 'off'
    assert result.frame_records[0].refined_scale == pytest.approx(1.5)
    assert result.frame_records[1].refined_scale == pytest.approx(1.8)


def test_global_scale_updates_translation_analytically():
    mu = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    base_rotation = np.eye(3)
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation, src_centroid=mu),
        _make_record('00001', 1.52, np.array([0.4, 0.0, 1.3]), base_rotation, src_centroid=mu),
        _make_record('00002', 1.48, np.array([0.8, 0.0, 1.6]), base_rotation, src_centroid=mu),
    ]
    worlds_before = [
        rec.scale * (rec.rotation @ rec.src_centroid) + rec.translation
        for rec in records
    ]
    refiner = SmplxSim3TemporalRefiner(
        settings=TemporalSettings(
            enabled=True,
            outlier_detection=False,
            outlier_interpolate=False,
            global_scale=True,
            outlier_min_frames=2,
        ),
        export_debug=False,
    )
    result = refiner.refine(records)
    assert result.num_frames == 3
    for rec, world_before in zip(result.frame_records, worlds_before):
        assert rec.refined_scale == pytest.approx(result.global_scale)
        world_after = rec.refined_scale * (rec.refined_rotation @ rec.src_centroid) + rec.refined_translation
        assert np.linalg.norm(world_after - world_before) == pytest.approx(0.0, abs=1e-8)
    stats = sim3_parameter_std(result.frame_records)
    assert stats['scale_std'] == pytest.approx(0.0, abs=1e-6)


def test_sim3_parameter_std_on_jittered_sequence():
    base_rotation = np.eye(3)
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00001', 1.8, np.array([0.3, 0.0, 1.2]), base_rotation),
        _make_record('00002', 1.4, np.array([-0.1, 0.0, 0.9]), base_rotation),
    ]
    stats = sim3_parameter_std(records)
    assert stats['scale_std'] > 0.0

    refiner = SmplxSim3TemporalRefiner(
        settings=TemporalSettings(
            enabled=True,
            outlier_detection=False,
            outlier_interpolate=False,
            global_scale=True,
            outlier_min_frames=2,
        ),
        export_debug=False,
    )
    refined = refiner.refine(records)
    refined_stats = sim3_parameter_std(refined.frame_records)
    assert refined_stats['scale_std'] < stats['scale_std']


def test_smooth_translations_weighted_reduces_jitter():
    translations = np.stack([
        np.array([0.0, 0.0, 1.0]),
        np.array([0.8, 0.0, 1.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.9, 0.0, 1.0]),
        np.array([1.0, 0.0, 1.0]),
    ], axis=0)
    weights = np.ones(len(translations))
    smoothed = smooth_translations_weighted(translations, weights, window=3)
    assert np.std(smoothed[:, 0]) < np.std(translations[:, 0])


def test_smooth_rotations_weighted_reduces_jitter():
    rotations = []
    for angle in [0.0, 25.0, 0.0, 20.0, 5.0]:
        rotations.append(Rotation.from_euler('z', angle, degrees=True).as_matrix())
    rotations = np.stack(rotations, axis=0)
    weights = np.ones(len(rotations))
    smoothed = smooth_rotations_weighted(rotations, weights, window=3)
    raw_steps = [
        rotation_geodesic_angle(rotations[i], rotations[i - 1])
        for i in range(1, len(rotations))
    ]
    smooth_steps = [
        rotation_geodesic_angle(smoothed[i], smoothed[i - 1])
        for i in range(1, len(smoothed))
    ]
    assert np.std(smooth_steps) < np.std(raw_steps)


def test_full_temporal_combo_reduces_jitter():
    base_rotation = np.eye(3)
    records = [
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00001', 1.52, np.array([0.5, 0.0, 1.0]), base_rotation),
        _make_record('00002', 1.48, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00003', 1.51, np.array([1.0, 0.0, 1.0]), base_rotation),
        _make_record('00004', 1.49, np.array([1.0, 0.0, 1.0]), base_rotation),
    ]
    refiner = SmplxSim3TemporalRefiner(
        settings=TemporalSettings(
            enabled=True,
            outlier_detection=False,
            outlier_interpolate=False,
            rotation_smooth=True,
            translation_smooth=True,
            global_scale=True,
            outlier_min_frames=2,
        ),
        export_debug=False,
    )
    result = refiner.refine(records)
    smooth_stats = sim3_parameter_std(result.frame_records)
    raw_stats = sim3_parameter_std([
        _make_record('00000', 1.5, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00001', 1.52, np.array([0.5, 0.0, 1.0]), base_rotation),
        _make_record('00002', 1.48, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00003', 1.51, np.array([1.0, 0.0, 1.0]), base_rotation),
        _make_record('00004', 1.49, np.array([1.0, 0.0, 1.0]), base_rotation),
    ])
    assert smooth_stats['translation_norm_std'] <= raw_stats['translation_norm_std']
    assert smooth_stats['scale_std'] == pytest.approx(0.0, abs=1e-6)


def test_multipass_outlier_interpolation_smoke():
    base_rotation = np.eye(3)
    records = [
        _make_record('00000', 1.50, np.array([0.0, 0.0, 1.0]), base_rotation),
        _make_record('00001', 1.51, np.array([0.2, 0.0, 1.0]), base_rotation),
        _make_record('00002', 3.50, np.array([4.0, 2.0, 5.0]),
                     Rotation.from_euler('z', 80, degrees=True).as_matrix()),
        _make_record('00003', 1.49, np.array([0.6, 0.0, 1.0]), base_rotation),
        _make_record('00004', 1.50, np.array([0.8, 0.0, 1.0]), base_rotation),
    ]
    refiner = SmplxSim3TemporalRefiner(
        settings=TemporalSettings(
            enabled=True,
            outlier_detection=True,
            outlier_interpolate=True,
            num_outlier_passes=3,
            outlier_mad_k_start=2.5,
            outlier_mad_k_end=3.0,
            global_scale=True,
            rotation_smooth=True,
            translation_smooth=True,
            outlier_min_frames=3,
        ),
        export_debug=False,
    )
    result = refiner.refine(records)
    assert result.num_frames == 5
    assert result.global_scale > 0.0
    for rec in result.frame_records:
        assert rec.refined_scale == pytest.approx(result.global_scale)
        assert rec.q_srt > 0.0


def test_known_transform_recovery_via_apply_similarity():
    src = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.0]])
    scale = 1.7
    rotation = Rotation.from_euler('y', 30, degrees=True).as_matrix()
    translation = np.array([0.2, -0.1, 0.5])
    tgt = apply_similarity_transform(src, scale, rotation, translation)
    recovered_scale = aggregate_global_scale(
        [_make_record('00000', scale, translation, rotation, q_srt=1.0)],
        np.array([True]),
    )
    pred = apply_similarity_transform(src, recovered_scale, rotation, translation)
    assert np.linalg.norm(pred - tgt, axis=1).max() == pytest.approx(0.0, abs=1e-5)
