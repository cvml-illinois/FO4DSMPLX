"""Export SMPL-X fits as visualizable mesh files (PLY)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

import numpy as np

from core.smplx_mesh import load_smplx_faces
from core.smplx_paths import resolve_data_dir, resolve_repo_root
from utils.file_io import ensure_dir, find_frame_dirs

if TYPE_CHECKING:
    from core.smplx_estimator import SMPLestXEstimator

SHARED_SHAPE_FILENAME = 'shared_shape_rest.ply'
FRAME_MESH_SUFFIX = '_smplx.ply'


def frame_mesh_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / f'{frame_id}{FRAME_MESH_SUFFIX}'


def shared_shape_path(data_dir: Path) -> Path:
    return data_dir / 'smplx' / SHARED_SHAPE_FILENAME


def zero_pose_smplx_params() -> dict:
    """Canonical SMPL-X rest pose (zero axis-angle, centered in model space)."""
    return {
        'root_pose': np.zeros(3, dtype=np.float32),
        'body_pose': np.zeros(63, dtype=np.float32),
        'lhand_pose': np.zeros(45, dtype=np.float32),
        'rhand_pose': np.zeros(45, dtype=np.float32),
        'jaw_pose': np.zeros(3, dtype=np.float32),
        'expression': np.zeros(10, dtype=np.float32),
        'cam_trans': np.zeros(3, dtype=np.float32),
    }


def write_mesh_ply(vertices: np.ndarray, faces: np.ndarray, output_path: Path) -> None:
    """Write a triangle mesh as PLY (viewable in MeshLab, Blender, etc.)."""
    import trimesh

    ensure_dir(output_path.parent)
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=False)
    mesh.export(str(output_path))


def export_frame_mesh_from_npz(npz_path: Path, ply_path: Path, faces: np.ndarray) -> None:
    """Export per-frame posed mesh from a finalized SMPL-X NPZ (camera space)."""
    data = np.load(npz_path, allow_pickle=True)
    if 'mesh_cam' not in data:
        raise KeyError(f'mesh_cam missing in {npz_path}')
    write_mesh_ply(data['mesh_cam'], faces, ply_path)


def export_shared_rest_shape(
    shared_beta: np.ndarray,
    estimator: 'SMPLestXEstimator',
    output_path: Path,
    faces: np.ndarray,
) -> None:
    """Export shared beta in a canonical rest pose (model root at origin)."""
    estimator.load_smplx_layer_only()
    z = zero_pose_smplx_params()
    mesh, _ = estimator._forward_smplx(
        shared_beta,
        z['root_pose'],
        z['body_pose'],
        z['lhand_pose'],
        z['rhand_pose'],
        z['jaw_pose'],
        z['expression'],
        z['cam_trans'],
    )
    write_mesh_ply(mesh, faces, output_path)


def load_shared_beta(data_dir: Path) -> Optional[np.ndarray]:
    beta_path = data_dir / 'smplx' / 'shared_beta.npz'
    if not beta_path.is_file():
        return None
    return np.load(beta_path, allow_pickle=True)['beta']


def count_frame_meshes(data_dir: Path, num_frames: Optional[int] = None) -> tuple[int, int]:
    frame_ids = find_frame_dirs(str(data_dir), max_frames=num_frames)
    present = sum(1 for fid in frame_ids if frame_mesh_path(data_dir, fid).is_file())
    return present, len(frame_ids)


def smplx_visualizations_complete(data_dir: Path, num_frames: Optional[int] = None) -> bool:
    prepared = resolve_data_dir(data_dir)
    present, total = count_frame_meshes(prepared, num_frames)
    if total == 0:
        return False
    return present == total and shared_shape_path(prepared).is_file()


def export_sequence_meshes(
    data_dir: str,
    frame_ids: List[str],
    repo_root: str,
    estimator: Optional['SMPLestXEstimator'] = None,
    shared_beta: Optional[np.ndarray] = None,
    skip_existing: bool = True,
) -> dict:
    """Export per-frame posed PLY meshes and one shared rest-shape PLY."""
    prepared = resolve_data_dir(data_dir)
    faces = load_smplx_faces(repo_root)
    exported_frames = 0
    skipped_frames = 0

    for frame_id in frame_ids:
        npz_path = prepared / frame_id / 'smplx' / f'{frame_id}_smplx.npz'
        ply_path = frame_mesh_path(prepared, frame_id)
        if not npz_path.is_file():
            continue
        if skip_existing and ply_path.is_file():
            skipped_frames += 1
            continue
        export_frame_mesh_from_npz(npz_path, ply_path, faces)
        exported_frames += 1

    rest_path = shared_shape_path(prepared)
    exported_shape = False
    beta = shared_beta if shared_beta is not None else load_shared_beta(prepared)
    if beta is not None and estimator is not None:
        if not skip_existing or not rest_path.is_file():
            export_shared_rest_shape(beta, estimator, rest_path, faces)
            exported_shape = True

    present_frames, total_frames = count_frame_meshes(prepared)
    return {
        'exported_frames': exported_frames,
        'skipped_frames': skipped_frames,
        'present_frames': present_frames,
        'total_frames': total_frames,
        'exported_shared_shape': exported_shape,
        'shared_shape_path': str(rest_path) if rest_path.is_file() else None,
    }


def ensure_smplx_visualizations(
    data_dir: str,
    estimator: 'SMPLestXEstimator',
    num_frames: Optional[int] = None,
    export_meshes: bool = True,
) -> Optional[dict]:
    """Export missing SMPL-X PLY files when NPZ outputs already exist."""
    if not export_meshes:
        return None

    prepared = resolve_data_dir(data_dir)
    frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
    if not frame_ids:
        return None

    present, total = count_frame_meshes(prepared, num_frames)
    if smplx_visualizations_complete(prepared, num_frames):
        return {
            'exported_frames': 0,
            'skipped_frames': present,
            'present_frames': present,
            'total_frames': total,
            'exported_shared_shape': False,
            'shared_shape_path': str(shared_shape_path(prepared)),
            'already_complete': True,
        }

    stats = export_sequence_meshes(
        str(prepared),
        frame_ids,
        str(resolve_repo_root(estimator.repo_root)),
        estimator=estimator,
        skip_existing=True,
    )
    stats['already_complete'] = False
    return stats


def format_export_summary(stats: dict) -> str:
    """Human-readable summary for export logs."""
    present = stats.get('present_frames', 0)
    total = stats.get('total_frames', 0)
    exported = stats.get('exported_frames', 0)
    skipped = stats.get('skipped_frames', 0)
    lines = [
        f'Frame meshes: {present}/{total} on disk '
        f'({exported} newly written, {skipped} already present)',
    ]
    if stats.get('exported_shared_shape'):
        lines.append(f"Shared rest shape: newly written -> {stats.get('shared_shape_path')}")
    elif stats.get('shared_shape_path'):
        lines.append(f"Shared rest shape: {stats['shared_shape_path']}")
    if stats.get('already_complete'):
        lines.append('SMPL-X mesh visualizations already complete.')
    return '\n'.join(lines)
