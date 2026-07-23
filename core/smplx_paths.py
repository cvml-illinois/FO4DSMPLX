"""Shared path helpers for SMPL-X integration."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

PathLike = Union[str, Path]

REQUIRED_SMPLX_FILES = (
    'smplx/SMPLX_NEUTRAL.pkl',
    'smplx/SMPLX_MALE.pkl',
    'smplx/SMPLX_FEMALE.pkl',
    'smplx/SMPLX_to_J14.pkl',
    'smplx/MANO_SMPLX_vertex_ids.pkl',
    'smplx/SMPL-X__FLAME_vertex_ids.npy',
)


def resolve_path(path: PathLike) -> Path:
    """Return an absolute, normalized path."""
    return Path(path).expanduser().resolve()


def resolve_repo_root(repo_root: PathLike) -> Path:
    """Resolve and validate the SMPLest-X repository root."""
    root = resolve_path(repo_root)
    if not root.is_dir():
        raise FileNotFoundError(f'SMPLest-X repo not found: {root}')
    return root


def resolve_data_dir(data_dir: PathLike) -> Path:
    """Resolve and validate a prepared scene directory."""
    root = resolve_path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'Prepared data directory not found: {root}')
    return root


def human_model_files_dir(repo_root: PathLike) -> Path:
    return resolve_repo_root(repo_root) / 'human_models' / 'human_model_files'


def validate_human_model_files(repo_root: PathLike) -> None:
    """Raise FileNotFoundError if required SMPL-X body model files are missing."""
    base = human_model_files_dir(repo_root)
    missing = [rel for rel in REQUIRED_SMPLX_FILES if not (base / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            'Missing SMPL-X body model files under '
            f'{base}:\n  - ' + '\n  - '.join(missing) +
            '\nRegister at https://smpl-x.is.tue.mpg.de/ and run '
            'bash scripts/download_smplx_checkpoints.sh'
        )


def frame_image_candidates(data_dir: Path, frame_id: str) -> Iterable[Path]:
    """Candidate source-image paths for SMPLest-X inference, most preferred first."""
    frame_dir = data_dir / frame_id
    names = (
        f'{frame_id}_original.png',
        f'{frame_id}_foreground.png',
    )
    for name in names:
        yield frame_dir / 'images' / name
        yield frame_dir / name


def find_frame_source_image(data_dir: PathLike, frame_id: str) -> Path:
    """Return the first existing source image for a frame."""
    root = resolve_data_dir(data_dir)
    tried = []
    for candidate in frame_image_candidates(root, frame_id):
        tried.append(candidate)
        if candidate.is_file():
            return candidate.resolve()
    tried_text = '\n  - '.join(str(p) for p in tried)
    raise FileNotFoundError(
        f'No SMPL-X source image found for frame {frame_id} under {root}.\n'
        f'Tried:\n  - {tried_text}'
    )
