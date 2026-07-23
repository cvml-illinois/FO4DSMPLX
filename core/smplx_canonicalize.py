"""Canonicalize SMPL-X camera meshes (pelvis center + optional root-rotation removal).

Used for SMPLest-X (and any NPZ with ``mesh_cam`` / ``joints_cam`` / ``root_pose``)
before ViTPose joint→DPG Sim(3) alignment. Scale/size normalization is intentionally
deferred — size stats are recorded so we can decide later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.smplx_coords import body_joint_indices_for_joints, load_smplx_frame
from core.smplx_export import write_mesh_ply
from core.smplx_mesh import load_smplx_faces
from core.smplx_paths import resolve_data_dir, resolve_repo_root
from core.stage_1a_artifacts import smplx_output_path
from utils.file_io import ensure_dir, find_frame_dirs

PELVIC_JOINT_INDEX = 0


def smplx_canon_npz_path(data_dir: Path, frame_id: str) -> Path:
    return Path(data_dir) / frame_id / 'smplx' / f'{frame_id}_smplx_canon.npz'


def smplx_canon_ply_path(data_dir: Path, frame_id: str) -> Path:
    return Path(data_dir) / frame_id / 'smplx' / f'{frame_id}_smplx_canon.ply'


def canonicalize_size_stats_path(data_dir: Path) -> Path:
    return Path(data_dir) / 'smplx' / 'canonicalize_size_stats.json'


def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle (3,) to a 3x3 rotation matrix."""
    aa = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    rotmat, _ = cv2.Rodrigues(aa)
    return np.asarray(rotmat, dtype=np.float64)


def canonicalize_mesh_and_joints(
    mesh_cam: np.ndarray,
    joints_cam: np.ndarray,
    root_pose: np.ndarray,
    *,
    remove_root_rot: bool = True,
    pelvis_index: int = PELVIC_JOINT_INDEX,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Pelvis-center (not centroid) and optionally undo root rotation.

    Transform applied to row-vector points ``X``:
      1. ``X' = X - pelvis``
      2. if ``remove_root_rot``: ``X'' = X' @ R_root``
         (equivalent to ``R_root^{-1} @ X'^T`` for column vectors)

    Returns:
        mesh_canon, joints_canon, meta dict with pelvis / R_root used.
    """
    mesh = np.asarray(mesh_cam, dtype=np.float64)
    joints = np.asarray(joints_cam, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[1] != 3:
        raise ValueError(f'joints_cam must be (J, 3), got {joints.shape}')
    if mesh.ndim != 2 or mesh.shape[1] != 3:
        raise ValueError(f'mesh_cam must be (V, 3), got {mesh.shape}')
    if not (0 <= int(pelvis_index) < len(joints)):
        raise IndexError(
            f'pelvis_index={pelvis_index} out of range for joints length {len(joints)}'
        )

    pelvis = joints[int(pelvis_index)].copy()
    mesh_c = mesh - pelvis[None, :]
    joints_c = joints - pelvis[None, :]

    root_aa = np.asarray(root_pose, dtype=np.float64).reshape(3)
    R_root = axis_angle_to_rotmat(root_aa)
    applied_remove = bool(remove_root_rot)
    if applied_remove:
        # v_canon = R^{-1} v_centered  =>  row: v @ R
        mesh_c = mesh_c @ R_root
        joints_c = joints_c @ R_root

    meta = {
        'pelvis_cam': pelvis.astype(np.float32),
        'root_pose_aa': root_aa.astype(np.float32),
        'root_rotmat': R_root.astype(np.float32),
        'remove_root_rot': np.array(applied_remove),
        'pelvis_index': np.array(int(pelvis_index), dtype=np.int32),
    }
    return mesh_c.astype(np.float32), joints_c.astype(np.float32), meta


def mesh_size_metrics(mesh: np.ndarray, joints: np.ndarray) -> Dict[str, float]:
    """Lightweight size diagnostics (no normalization applied)."""
    mesh = np.asarray(mesh, dtype=np.float64)
    joints = np.asarray(joints, dtype=np.float64)
    mins = mesh.min(axis=0)
    maxs = mesh.max(axis=0)
    extents = maxs - mins
    body_idx = body_joint_indices_for_joints(joints)
    body = joints[body_idx]
    # Mean pairwise distance among body anchors (scale-sensitive).
    diffs = body[:, None, :] - body[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    iu = np.triu_indices(len(body), k=1)
    pair = dists[iu]
    return {
        'bbox_diag': float(np.linalg.norm(extents)),
        'bbox_x': float(extents[0]),
        'bbox_y': float(extents[1]),
        'bbox_z': float(extents[2]),
        'body_pair_mean': float(pair.mean()) if pair.size else 0.0,
        'body_pair_std': float(pair.std()) if pair.size else 0.0,
        'shoulder_width': float(np.linalg.norm(body[7] - body[8])),  # L/R shoulder in BODY order
        'hip_width': float(np.linalg.norm(body[1] - body[2])),
    }


@dataclass
class CanonFrameResult:
    frame_id: str
    npz_path: Path
    ply_path: Optional[Path]
    metrics_raw: Dict[str, float]
    metrics_canon: Dict[str, float]


def canonicalize_frame(
    data_dir: str,
    frame_id: str,
    *,
    remove_root_rot: bool = True,
    export_ply: bool = True,
    repo_root: Optional[str] = None,
    overwrite: bool = True,
) -> Optional[CanonFrameResult]:
    """Canonicalize one fitted frame and write ``*_smplx_canon.npz``."""
    prepared = resolve_data_dir(data_dir)
    smplx = load_smplx_frame(str(prepared), frame_id)
    if smplx is None:
        return None
    if 'mesh_cam' not in smplx or 'joints_cam' not in smplx:
        raise KeyError(f'{frame_id}: missing mesh_cam/joints_cam')
    if 'root_pose' not in smplx:
        raise KeyError(
            f'{frame_id}: missing root_pose (required for remove_root_rot / R_root). '
            'Re-run SMPLest-X or WHAC estimation that exports root_pose.'
        )

    out_npz = smplx_canon_npz_path(prepared, frame_id)
    if out_npz.is_file() and not overwrite:
        data = np.load(out_npz, allow_pickle=True)
        metrics_canon = {
            k.replace('metric_', ''): float(data[k])
            for k in data.files
            if k.startswith('metric_')
        }
        return CanonFrameResult(
            frame_id=frame_id,
            npz_path=out_npz,
            ply_path=smplx_canon_ply_path(prepared, frame_id) if export_ply else None,
            metrics_raw={},
            metrics_canon=metrics_canon,
        )

    mesh_cam = np.asarray(smplx['mesh_cam'], dtype=np.float32)
    joints_cam = np.asarray(smplx['joints_cam'], dtype=np.float32)
    root_pose = np.asarray(smplx['root_pose'], dtype=np.float32)

    mesh_canon, joints_canon, meta = canonicalize_mesh_and_joints(
        mesh_cam,
        joints_cam,
        root_pose,
        remove_root_rot=remove_root_rot,
    )

    metrics_raw = mesh_size_metrics(mesh_cam, joints_cam)
    metrics_canon = mesh_size_metrics(mesh_canon, joints_canon)

    record: Dict[str, np.ndarray] = {
        'mesh_canon': mesh_canon,
        'joints_canon': joints_canon,
        'mesh_cam': mesh_cam,  # keep raw for reference / projection debug
        'joints_cam': joints_cam,
        'root_pose': root_pose,
        'remove_root_rot': meta['remove_root_rot'],
        'pelvis_cam': meta['pelvis_cam'],
        'root_rotmat': meta['root_rotmat'],
        'pelvis_index': meta['pelvis_index'],
        'source_fit': np.array(str(smplx.get('source', 'smplest_x'))),
    }
    for key, value in metrics_canon.items():
        record[f'metric_{key}'] = np.float32(value)

    # Preserve useful fit metadata when present.
    for key in ('focal', 'princpt', 'image_size', 'beta', 'shared_beta', 'bbox_xywh', 'bbox_processed'):
        if key in smplx:
            record[key] = smplx[key]

    ensure_dir(out_npz.parent)
    np.savez(str(out_npz), **record)

    ply_path = None
    if export_ply:
        if repo_root is None:
            repo_root = str(resolve_repo_root('third_party/SMPLest-X'))
        faces = load_smplx_faces(repo_root)
        ply_path = smplx_canon_ply_path(prepared, frame_id)
        write_mesh_ply(mesh_canon, faces, ply_path)

    return CanonFrameResult(
        frame_id=frame_id,
        npz_path=out_npz,
        ply_path=ply_path,
        metrics_raw=metrics_raw,
        metrics_canon=metrics_canon,
    )


def load_smplx_canon_frame(data_dir: str, frame_id: str) -> Optional[Dict]:
    """Load ``{frame}_smplx_canon.npz`` if present."""
    path = smplx_canon_npz_path(resolve_data_dir(data_dir), frame_id)
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def merge_canon_into_smplx(
    smplx: Dict[str, np.ndarray],
    canon: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Attach canon mesh/joints onto a fit dict for alignment consumers."""
    out = dict(smplx)
    out['mesh_canon'] = np.asarray(canon['mesh_canon'], dtype=np.float32)
    out['joints_canon'] = np.asarray(canon['joints_canon'], dtype=np.float32)
    out['remove_root_rot'] = canon.get('remove_root_rot', np.array(True))
    if 'pelvis_cam' in canon:
        out['canon_pelvis_cam'] = canon['pelvis_cam']
    if 'root_rotmat' in canon:
        out['canon_root_rotmat'] = canon['root_rotmat']
    return out


def load_smplx_frame_for_align(
    data_dir: str,
    frame_id: str,
    align_source: str = 'cam',
) -> Optional[Dict]:
    """Load fit NPZ and, when aligning from canon, merge ``*_smplx_canon.npz``.

    ``align_source`` in {``canon``, ``canonical``, ``canonicalized``, ``auto``}
    will attach canon fields when the canon artifact exists. ``auto`` prefers
    canon when present without requiring it.
    """
    smplx = load_smplx_frame(data_dir, frame_id)
    if smplx is None:
        return None

    mode = str(align_source).lower()
    needs_canon = mode in ('canon', 'canonical', 'canonicalized')
    prefer_canon = needs_canon or mode == 'auto'
    if not prefer_canon:
        return smplx

    canon = load_smplx_canon_frame(data_dir, frame_id)
    if canon is None:
        if needs_canon:
            raise FileNotFoundError(
                f'Missing canonical mesh for {frame_id}: '
                f'{smplx_canon_npz_path(resolve_data_dir(data_dir), frame_id)}. '
                'Run scripts/1_2a_smplx_canonicalize.py first.'
            )
        return smplx
    return merge_canon_into_smplx(smplx, canon)


def canonicalize_sequence(
    data_dir: str,
    *,
    num_frames: Optional[int] = None,
    remove_root_rot: bool = True,
    export_ply: bool = True,
    repo_root: Optional[str] = None,
    overwrite: bool = True,
    frame_ids: Optional[Sequence[str]] = None,
) -> List[CanonFrameResult]:
    """Canonicalize all fitted frames and write clip-level size stats."""
    prepared = resolve_data_dir(data_dir)
    if frame_ids is None:
        frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
    fitted = [fid for fid in frame_ids if smplx_output_path(prepared, fid).is_file()]
    if not fitted:
        raise RuntimeError(
            f'No SMPL-X fits under {prepared}. Run SMPLest-X estimation first.'
        )

    if repo_root is None:
        repo_root = str(resolve_repo_root('third_party/SMPLest-X'))

    results: List[CanonFrameResult] = []
    print('=' * 80)
    print('SMPL-X mesh canonicalization')
    print('=' * 80)
    print(f'  Directory: {prepared}')
    print(f'  Frames: {len(fitted)}/{len(frame_ids)} fitted')
    print(f'  remove_root_rot: {remove_root_rot}')
    print(f'  pelvis center: joint index {PELVIC_JOINT_INDEX} (not centroid)')
    print('=' * 80)

    for frame_id in fitted:
        result = canonicalize_frame(
            str(prepared),
            frame_id,
            remove_root_rot=remove_root_rot,
            export_ply=export_ply,
            repo_root=repo_root,
            overwrite=overwrite,
        )
        if result is None:
            continue
        results.append(result)
        print(
            f'  [{frame_id}] bbox_diag raw={result.metrics_raw.get("bbox_diag", float("nan")):.4f} '
            f'canon={result.metrics_canon.get("bbox_diag", float("nan")):.4f} '
            f'-> {result.npz_path.name}'
        )

    _write_size_stats(prepared, results, remove_root_rot=remove_root_rot)
    print('=' * 80)
    print(f'  Wrote {len(results)} canonical frame(s)')
    print(f'  Size stats: {canonicalize_size_stats_path(prepared)}')
    print('=' * 80)
    return results


def _write_size_stats(
    prepared: Path,
    results: Sequence[CanonFrameResult],
    *,
    remove_root_rot: bool,
) -> Path:
    """Persist per-frame and summary size metrics for later scale decisions."""
    ensure_dir(prepared / 'smplx')
    out_path = canonicalize_size_stats_path(prepared)

    def _stack(key: str, which: str) -> List[float]:
        vals = []
        for r in results:
            metrics = r.metrics_canon if which == 'canon' else r.metrics_raw
            if key in metrics:
                vals.append(float(metrics[key]))
        return vals

    summary = {}
    for which in ('raw', 'canon'):
        for key in (
            'bbox_diag',
            'body_pair_mean',
            'shoulder_width',
            'hip_width',
            'bbox_x',
            'bbox_y',
            'bbox_z',
        ):
            vals = _stack(key, which)
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            summary[f'{which}_{key}_mean'] = float(arr.mean())
            summary[f'{which}_{key}_std'] = float(arr.std())
            summary[f'{which}_{key}_min'] = float(arr.min())
            summary[f'{which}_{key}_max'] = float(arr.max())
            summary[f'{which}_{key}_cv'] = (
                float(arr.std() / arr.mean()) if arr.mean() > 1e-8 else float('nan')
            )

    payload = {
        'remove_root_rot': bool(remove_root_rot),
        'n_frames': len(results),
        'pelvis_index': PELVIC_JOINT_INDEX,
        'note': (
            'Scale not normalized. Compare canon_*_cv / raw_*_cv — '
            'shared beta should keep sizes similar across frames.'
        ),
        'summary': summary,
        'frames': [
            {
                'frame_id': r.frame_id,
                'raw': r.metrics_raw,
                'canon': r.metrics_canon,
            }
            for r in results
        ],
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    return out_path


class SmplxCanonicalizer:
    """Config-driven wrapper around :func:`canonicalize_sequence`."""

    def __init__(
        self,
        *,
        remove_root_rot: bool = True,
        export_ply: bool = True,
        repo_root: str,
        overwrite: bool = True,
    ):
        self.remove_root_rot = bool(remove_root_rot)
        self.export_ply = bool(export_ply)
        self.repo_root = str(repo_root)
        self.overwrite = bool(overwrite)

    @classmethod
    def from_config(cls, config):
        from utils.config import Config

        if not isinstance(config, Config):
            config = Config(config)
        repo = config.get(
            'stage_1.smplx.repo_root',
            Path(__file__).resolve().parent.parent / 'third_party' / 'SMPLest-X',
        )
        return cls(
            remove_root_rot=bool(
                config.get('stage_1.smplx.canonicalize.remove_root_rot', True)
            ),
            export_ply=bool(config.get('stage_1.smplx.canonicalize.export_ply', True)),
            repo_root=str(resolve_repo_root(repo)),
            overwrite=bool(config.get('stage_1.smplx.canonicalize.overwrite', True)),
        )

    def run(
        self,
        data_dir: str,
        num_frames: Optional[int] = None,
    ) -> List[CanonFrameResult]:
        return canonicalize_sequence(
            data_dir,
            num_frames=num_frames,
            remove_root_rot=self.remove_root_rot,
            export_ply=self.export_ply,
            repo_root=self.repo_root,
            overwrite=self.overwrite,
        )
