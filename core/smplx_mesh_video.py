"""Export per-frame rasterized SMPL-X mesh videos for temporal consistency review."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.smplx_alignment import smplx_world_npz_path
from core.smplx_coords import load_frame_camera
from core.smplx_mesh import load_smplx_faces, render_smplx_mesh_rgb
from core.smplx_paths import resolve_data_dir, resolve_repo_root
from utils.file_io import ensure_dir, find_frame_dirs
from utils.video import images_to_video


def export_smplx_mesh_frames(
    data_dir: str,
    output_dir: str,
    repo_root: str,
    *,
    num_frames: Optional[int] = None,
    device: str = 'cuda',
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    background_color: Tuple[int, int, int] = (0, 0, 0),
) -> List[Path]:
    """Render fitted frames to PNGs using the input (global) camera per frame."""
    prepared = resolve_data_dir(data_dir)
    out_dir = Path(output_dir)
    ensure_dir(out_dir)

    frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
    fitted = [
        fid for fid in frame_ids
        if smplx_world_npz_path(prepared, fid).is_file()
    ]
    if not fitted:
        raise RuntimeError(f'No aligned SMPL-X world meshes under {prepared}')

    faces = load_smplx_faces(repo_root)
    written: List[Path] = []

    print('=' * 80)
    print('SMPL-X mesh visualization export')
    print('=' * 80)
    print(f'  Directory: {prepared}')
    print(f'  Frames: {len(fitted)}/{len(frame_ids)} fitted')
    print(f'  Output: {out_dir}')
    print('=' * 80)

    for frame_id in fitted:
        world = np.load(smplx_world_npz_path(prepared, frame_id))
        mesh_world = np.asarray(world['mesh_world'], dtype=np.float32)
        extrinsic, intrinsic, image_size = load_frame_camera(str(prepared), frame_id)
        rgb = render_smplx_mesh_rgb(
            mesh_world,
            faces,
            extrinsic,
            intrinsic,
            image_size,
            device=device,
            mesh_color=mesh_color,
            use_normal_shading=use_normal_shading,
            background_color=background_color,
        )
        out_path = out_dir / f'{frame_id}.png'
        cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        written.append(out_path)
        print(f'  [{frame_id}] -> {out_path.name}')

    print('=' * 80)
    print(f'  Wrote {len(written)} frame(s)')
    print('=' * 80)
    return written


def export_smplx_mesh_video(
    data_dir: str,
    output_video: str,
    repo_root: str,
    *,
    num_frames: Optional[int] = None,
    fps: int = 10,
    device: str = 'cuda',
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    keep_frames: bool = False,
) -> Path:
    """Render aligned SMPL-X meshes and encode an MP4 on black background."""
    prepared = resolve_data_dir(data_dir)
    video_path = Path(output_video)
    if not video_path.is_absolute():
        video_path = prepared / video_path
    ensure_dir(video_path.parent)

    frames_dir = video_path.parent / f'{video_path.stem}_frames'
    export_smplx_mesh_frames(
        str(prepared),
        str(frames_dir),
        repo_root,
        num_frames=num_frames,
        device=device,
        mesh_color=mesh_color,
        use_normal_shading=use_normal_shading,
        background_color=(0, 0, 0),
    )

    if not images_to_video(str(frames_dir), str(video_path), fps=fps, pattern='*.png'):
        raise RuntimeError(f'Failed to encode video: {video_path}')

    if not keep_frames:
        for png in frames_dir.glob('*.png'):
            png.unlink()
        if not any(frames_dir.iterdir()):
            frames_dir.rmdir()

    print(f'Video: {video_path}')
    return video_path


class SMPLXMeshVideoExporter:
    @classmethod
    def from_config(cls, config):
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        return cls(
            repo_root=str(resolve_repo_root(config.get('stage_1.smplx.repo_root'))),
            fps=config.get('stage_1.rendering.fps', 10),
            device=config.get('common.device', 'cuda'),
            mesh_color=tuple(int(x) for x in config.get(
                'stage_1.smplx.visualization.mesh_color', [210, 175, 140]
            )),
            use_normal_shading=config.get('stage_1.smplx.visualization.normal_shading', True),
        )

    def __init__(self,
                 repo_root: str,
                 fps: int = 10,
                 device: str = 'cuda',
                 mesh_color: Tuple[int, int, int] = (210, 175, 140),
                 use_normal_shading: bool = True):
        self.repo_root = repo_root
        self.fps = fps
        self.device = device
        self.mesh_color = mesh_color
        self.use_normal_shading = use_normal_shading

    def export(self,
               data_dir: str,
               output_video: Optional[str] = None,
               num_frames: Optional[int] = None,
               keep_frames: bool = False) -> Path:
        prepared = resolve_data_dir(data_dir)
        if output_video is None:
            output_video = str(prepared / 'smplx' / 'smplx_world_mesh_preview.mp4')
        return export_smplx_mesh_video(
            str(prepared),
            output_video,
            self.repo_root,
            num_frames=num_frames,
            fps=self.fps,
            device=self.device,
            mesh_color=self.mesh_color,
            use_normal_shading=self.use_normal_shading,
            keep_frames=keep_frames,
        )
