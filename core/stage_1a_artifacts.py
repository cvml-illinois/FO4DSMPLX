"""Stage 1A artifact checks for resume/preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from core.smplx_paths import resolve_data_dir
from utils.config import Config
from utils.file_io import find_frame_dirs

PathLike = Union[str, Path]


def smplx_proxy_density_requirements(config) -> Tuple[bool, int]:
    """Return (require_dense, min_surface_samples) from scene config."""
    if not isinstance(config, Config):
        config = Config(config)
    min_surface = int(config.get('stage_1.smplx.proxy.surface_samples', 0))
    return min_surface > 0, min_surface


def is_human_smplx_pipeline(config) -> bool:
    """True when Stage 1A should skip VGGT/SV4D and use SMPL-X-only flow."""
    if not isinstance(config, Config):
        config = Config(config)
    if not config.get('stage_1.smplx.enabled', False):
        return False
    return config.get('stage_1.smplx.pipeline_mode', 'default') == 'human_only'


def is_direct_stage0_preparation(config) -> bool:
    """True when Stage 0 should prepare frames directly from raw images/masks."""
    if not isinstance(config, Config):
        config = Config(config)
    mode = config.get('stage_0.preparation.mode', 'auto')
    if mode == 'direct':
        return True
    if mode == 'multiview':
        if is_human_smplx_pipeline(config):
            raise ValueError(
                'stage_0.preparation.mode=multiview is incompatible with '
                'stage_1.smplx.pipeline_mode=human_only. Use mode: direct or auto.'
            )
        return False
    return is_human_smplx_pipeline(config)


def is_human_only_minimal_preparation(config) -> bool:
    """True when Stage 0 should write only original image + FG mask per frame."""
    if not isinstance(config, Config):
        config = Config(config)
    if not is_human_smplx_pipeline(config):
        return False
    return bool(config.get('stage_0.preparation.human_only_minimal', True))


def frame_has_multiview_prep_images(data_dir: Path, frame_id: str) -> bool:
    """True when a frame has SV4D multiview view images (e.g. {frame}_0.png)."""
    images_dir = data_dir / frame_id / 'images'
    if not images_dir.is_dir():
        return False
    prefix = f'{frame_id}_'
    for path in images_dir.glob(f'{frame_id}_*.png'):
        suffix = path.stem[len(prefix):]
        if suffix.isdigit():
            return True
    return False


def count_multiview_prep_frames(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
) -> Tuple[int, int, List[str]]:
    """Return (present, total, frame_ids) with multiview view images on disk."""
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    with_views = [fid for fid in frame_ids if frame_has_multiview_prep_images(data_dir, fid)]
    return len(with_views), len(frame_ids), with_views


def require_human_only_preparation(data_dir: PathLike, num_frames: Optional[int] = None) -> None:
    """Raise when prepared data includes SV4D multiview view artifacts."""
    present, total, frame_ids = count_multiview_prep_frames(data_dir, num_frames)
    if present == 0:
        return
    sample = ', '.join(frame_ids[:5])
    suffix = f' ... (+{len(frame_ids) - 5} more)' if len(frame_ids) > 5 else ''
    raise RuntimeError(
        f'Human-only SMPL-X pipeline found multiview preparation artifacts on '
        f'{present}/{total} frame(s) under {data_dir}.\n'
        f'  Examples: {sample}{suffix}\n'
        f'  Re-run Stage 0 with stage_0.preparation.mode: direct '
        f'(or auto + pipeline_mode: human_only).'
    )


def pipeline_step_groups(config) -> dict:
    """Stage step names for orchestration (full pipeline, resume_from)."""
    stage_0 = ['preparation']
    stage_1 = ['smplx', 'monocular', 'smplx_align', 'build_proxy', 'render']
    return {'stage_0': stage_0, 'stage_1': stage_1, 'all': stage_0 + stage_1 + ['video']}


def _data_dir(data_dir: PathLike) -> Path:
    return resolve_data_dir(data_dir)


def _frame_ids(data_dir: Path, num_frames: Optional[int]) -> List[str]:
    return find_frame_dirs(str(data_dir), max_frames=num_frames)


def foreground_5_views_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'pointcloud' / f'{frame_id}_foreground_5_views.npz'


def smplx_output_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / f'{frame_id}_smplx.npz'


def _smplx_npz_source(npz_path: Path) -> Optional[str]:
    """Return the estimation backend tag stored in an on-disk NPZ, if any."""
    if not npz_path.is_file():
        return None
    try:
        data = np.load(npz_path, allow_pickle=True)
        if 'source' in data:
            return str(data['source'])
    except Exception:
        return None
    return None


def smplx_backend_mismatch(
    data_dir: PathLike,
    expected_backend: str,
    num_frames: Optional[int] = None,
) -> List[str]:
    """Frame IDs whose on-disk SMPL-X NPZ source tag differs from expected backend."""
    expected = expected_backend.lower()
    if expected in ('smplest-x', 'smplest'):
        expected = 'smplest_x'
    if expected != 'smplest_x':
        return []

    data_dir = _data_dir(data_dir)
    mismatched: List[str] = []

    for frame_id in _frame_ids(data_dir, num_frames):
        path = smplx_output_path(data_dir, frame_id)
        if not path.is_file():
            continue
        source = _smplx_npz_source(path)
        if source is None:
            continue
        if source != expected:
            mismatched.append(frame_id)
    return mismatched


def aligned_output_paths(data_dir: Path, frame_id: str) -> Tuple[Path, Path]:
    pc = data_dir / frame_id / 'pointcloud'
    return (
        pc / f'{frame_id}_foreground_5_views_aligned_smooth.npz',
        pc / f'{frame_id}_foreground_5_views_aligned.npz',
    )


def foreground_1_view_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'pointcloud' / f'{frame_id}_foreground_1_view.npz'


def smplx_world_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'smplx' / f'{frame_id}_smplx_world.npz'


def smplx_proxy_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'pointcloud' / f'{frame_id}_foreground_smplx_proxy.npz'


def smplx_proxy_is_dense(npz_path: Path, min_surface_samples: int = 1) -> bool:
    """True when an on-disk proxy includes surface densification (not vertices-only)."""
    if not npz_path.is_file():
        return False
    try:
        data = np.load(npz_path, allow_pickle=True)
        if min_surface_samples <= 0:
            return True
        if 'num_surface_samples' in data and int(data['num_surface_samples']) >= min_surface_samples:
            return True
        if 'source' in data and str(data['source']) == 'smplx_world_dense':
            return True
        if 'surface_samples' in data and int(data['surface_samples']) >= min_surface_samples:
            return True
        points = data.get('points')
        # Dense proxy = ~80k surface + ~10k verts; sparse mesh-only ~10k.
        if points is not None and len(points) >= max(50000, min_surface_samples):
            return True
    except Exception:
        return False
    return False


def _count_present(
    data_dir: Path,
    frame_ids: List[str],
    path_fn: Callable[[Path, str], Path],
) -> Tuple[int, List[str]]:
    missing = [fid for fid in frame_ids if not path_fn(data_dir, fid).is_file()]
    return len(frame_ids) - len(missing), missing


def count_foreground_5_views(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
) -> Tuple[int, int, List[str]]:
    """Return (present, total, missing_frame_ids)."""
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    present, missing = _count_present(data_dir, frame_ids, foreground_5_views_path)
    return present, len(frame_ids), missing


def count_smplx_outputs(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
) -> Tuple[int, int, List[str]]:
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    present, missing = _count_present(data_dir, frame_ids, smplx_output_path)
    return present, len(frame_ids), missing


def count_aligned_outputs(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
) -> Tuple[int, int, List[str]]:
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    missing = []
    for fid in frame_ids:
        smooth, aligned = aligned_output_paths(data_dir, fid)
        if not smooth.is_file() and not aligned.is_file():
            missing.append(fid)
    present = len(frame_ids) - len(missing)
    return present, len(frame_ids), missing


def count_foreground_1_views(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
) -> Tuple[int, int, List[str]]:
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    present, missing = _count_present(data_dir, frame_ids, foreground_1_view_path)
    return present, len(frame_ids), missing


def count_smplx_world_outputs(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
) -> Tuple[int, int, List[str]]:
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    fitted = [fid for fid in frame_ids if smplx_output_path(data_dir, fid).is_file()]
    present, missing = _count_present(data_dir, fitted, smplx_world_path)
    return present, len(fitted), missing


def count_smplx_proxy_outputs(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
    require_dense: bool = False,
    min_surface_samples: int = 0,
) -> Tuple[int, int, List[str]]:
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    fitted = [fid for fid in frame_ids if smplx_world_path(data_dir, fid).is_file()]
    missing = []
    for fid in fitted:
        path = smplx_proxy_path(data_dir, fid)
        if not path.is_file():
            missing.append(fid)
        elif require_dense and not smplx_proxy_is_dense(path, min_surface_samples):
            missing.append(fid)
    present = len(fitted) - len(missing)
    return present, len(fitted), missing


def smplx_proxy_outputs_complete(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
    require_dense: bool = False,
    min_surface_samples: int = 0,
) -> bool:
    present, total, _ = count_smplx_proxy_outputs(
        data_dir, num_frames, require_dense=require_dense, min_surface_samples=min_surface_samples
    )
    return total > 0 and present == total


def smplx_outputs_complete(data_dir: PathLike, num_frames: Optional[int] = None) -> bool:
    present, total, _ = count_smplx_outputs(data_dir, num_frames)
    return total > 0 and present == total


def smplx_outputs_any(data_dir: PathLike, num_frames: Optional[int] = None) -> bool:
    present, _, _ = count_smplx_outputs(data_dir, num_frames)
    return present > 0


def smplx_world_outputs_complete(data_dir: PathLike, num_frames: Optional[int] = None) -> bool:
    present, total, _ = count_smplx_world_outputs(data_dir, num_frames)
    return total > 0 and present == total


def monocular_outputs_complete(data_dir: PathLike, num_frames: Optional[int] = None) -> bool:
    present, total, _ = count_foreground_1_views(data_dir, num_frames)
    return total > 0 and present == total


def require_foreground_5_views(data_dir: PathLike, num_frames: Optional[int] = None) -> None:
    present, total, missing = count_foreground_5_views(data_dir, num_frames)
    if total == 0:
        raise ValueError(f'No frames found in: {data_dir}')
    if present < total:
        sample = ', '.join(missing[:5])
        suffix = f' ... (+{len(missing) - 5} more)' if len(missing) > 5 else ''
        raise FileNotFoundError(
            f'Missing foreground 5-view point clouds for {total - present}/{total} frame(s) '
            f'under {data_dir}.\n'
            f'  Expected: {{frame_id}}/pointcloud/{{frame_id}}_foreground_5_views.npz\n'
            f'  Missing examples: {sample}{suffix}\n'
            f'  Run the foreground step first: --resume_from foreground'
        )


def recommend_resume_from(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
    requested: Optional[str] = None,
) -> Optional[str]:
    """Pick a safe resume step based on artifacts on disk."""
    data_dir = _data_dir(data_dir)
    present_5, total, _ = count_foreground_5_views(data_dir, num_frames)
    if total == 0:
        return requested

    present_smplx, _, _ = count_smplx_outputs(data_dir, num_frames)
    present_aligned, _, _ = count_aligned_outputs(data_dir, num_frames)

    if present_5 < total:
        return 'foreground'
    if requested in ('align',) and present_smplx < total:
        return 'smplx'
    if present_aligned < total:
        if present_smplx >= total:
            return 'align'
        return 'smplx'
    return requested


def recommend_smplx_resume_from(
    data_dir: PathLike,
    num_frames: Optional[int] = None,
    requested: Optional[str] = None,
) -> Optional[str]:
    """Resume helper for the SMPL-X human pipeline.

    Partial SMPL-X sequences are supported: once any ``*_smplx.npz`` exists,
    ``monocular`` / ``smplx_align`` resume steps are not downgraded to ``smplx``.
    """
    data_dir = _data_dir(data_dir)
    frame_ids = _frame_ids(data_dir, num_frames)
    if not frame_ids:
        return requested

    present_smplx, total_frames, _ = count_smplx_outputs(data_dir, num_frames)
    present_mono, _, _ = count_foreground_1_views(data_dir, num_frames)
    present_world, total_fitted, _ = count_smplx_world_outputs(data_dir, num_frames)
    present_proxy, _, _ = count_smplx_proxy_outputs(
        data_dir, num_frames, require_dense=True, min_surface_samples=1
    )

    if present_smplx == 0:
        return 'smplx'

    if requested in ('monocular', 'smplx_align', 'build_proxy'):
        return requested
    if requested == 'smplx':
        return 'smplx'

    if present_mono < total_frames:
        return 'monocular'
    if total_fitted > 0 and present_world < total_fitted:
        return 'smplx_align'
    if total_fitted > 0 and present_proxy < total_fitted:
        return 'build_proxy'
    return requested


def create_stage_1a_pipeline(config):
    """Instantiate the human-only Stage 1A SMPL-X pipeline."""
    from pipeline.stage_1a_smplx_pipeline import Stage1ASmplxPipeline
    return Stage1ASmplxPipeline(config)
