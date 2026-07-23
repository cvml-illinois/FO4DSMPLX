"""Rasterize pelvis-centered / root-derotated SMPL-X meshes for visual QA.

Canonical meshes live near the origin (not in the estimation camera), so this
module places a fixed frontal view camera rather than reusing fit intrinsics.

Framing depends on ``remove_root_rot`` stored in the canon NPZ: Y-up identity
meshes need an OpenCV remap; pelvis-centered camera meshes must not.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.smplx_canonicalize import load_smplx_canon_frame, smplx_canon_npz_path
from core.smplx_mesh import (
    load_smplx_faces,
    mesh_rgb_from_normal_vis,
    render_smplx_depth_normal_camspace,
)
from core.smplx_paths import resolve_data_dir, resolve_repo_root
from utils.file_io import ensure_dir, find_frame_dirs
from utils.video import images_to_video


def canon_mesh_to_view_camera(
    mesh_canon: np.ndarray,
    image_size: Tuple[int, int],
    *,
    margin: float = 1.25,
    focal_scale: float = 1.1,
    remove_root_rot: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map canon mesh into an OpenCV camera frame that frames the body.

    When ``remove_root_rot`` is True, the mesh is approximately SMPL-X identity
    (Y-up, facing -Z). Convert to OpenCV (X right, Y down, Z forward), then
    push along +Z so the pelvis sits on the optical axis at a framing depth.

    When False, the mesh is only pelvis-centered camera-space (already OpenCV).
    Skip the Y/Z remapping — that 180° flip is what made no-WRR previews appear
    upside-down and backwards — and only push along +Z for framing.
    """
    H, W = int(image_size[0]), int(image_size[1])
    v = np.asarray(mesh_canon, dtype=np.float64)
    if remove_root_rot:
        # Y-up, -Z facing  ->  OpenCV cam
        v_cv = np.stack([v[:, 0], -v[:, 1], -v[:, 2]], axis=1)
    else:
        v_cv = np.asarray(v, dtype=np.float64).copy()

    xy_extent = float(np.max(np.abs(v_cv[:, :2]))) + 1e-6
    focal = float(max(H, W)) * float(focal_scale)
    half = 0.5 * float(min(H, W)) / max(float(margin), 1e-3)
    depth = xy_extent * focal / half
    v_cv[:, 2] += depth

    focal_arr = np.array([focal, focal], dtype=np.float64)
    princpt = np.array([W * 0.5, H * 0.5], dtype=np.float64)
    return v_cv.astype(np.float32), focal_arr, princpt


def export_smplx_canon_mesh_frames(
    data_dir: str,
    output_dir: str,
    repo_root: str,
    *,
    num_frames: Optional[int] = None,
    device: str = 'cuda',
    image_size: Tuple[int, int] = (480, 832),
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    background_color: Tuple[int, int, int] = (0, 0, 0),
    draw_axes: bool = True,
) -> List[Path]:
    """Render canonicalized meshes to PNGs with a fixed frontal camera."""
    prepared = resolve_data_dir(data_dir)
    out_dir = Path(output_dir)
    ensure_dir(out_dir)

    frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
    fitted = [
        fid for fid in frame_ids
        if smplx_canon_npz_path(prepared, fid).is_file()
    ]
    if not fitted:
        raise RuntimeError(
            f'No canonical SMPL-X meshes under {prepared}. '
            'Run scripts/1_2a_smplx_canonicalize.py first.'
        )

    faces = load_smplx_faces(repo_root)
    written: List[Path] = []

    print('=' * 80)
    print('SMPL-X canonical mesh visualization export')
    print('=' * 80)
    print(f'  Directory: {prepared}')
    print(f'  Frames: {len(fitted)}/{len(frame_ids)} canonical')
    print(f'  Image size: {image_size}')
    print(f'  Device: {device}')
    print(f'  Output: {out_dir}')
    print('=' * 80)

    for frame_id in fitted:
        canon = load_smplx_canon_frame(str(prepared), frame_id)
        if canon is None or 'mesh_canon' not in canon:
            print(f'  [{frame_id}] skip: missing mesh_canon')
            continue

        mesh_canon = np.asarray(canon['mesh_canon'], dtype=np.float32)
        # Prefer stored image_size when present, else caller default.
        if 'image_size' in canon:
            size = np.asarray(canon['image_size'], dtype=np.int64).reshape(-1)
            if size.size >= 2:
                image_size = (int(size[0]), int(size[1]))

        remove_root_rot = True
        if 'remove_root_rot' in canon:
            remove_root_rot = bool(np.asarray(canon['remove_root_rot']).reshape(-1)[0])

        mesh_view, focal, princpt = canon_mesh_to_view_camera(
            mesh_canon, image_size, remove_root_rot=remove_root_rot
        )
        depth, normal_vis, mask = render_smplx_depth_normal_camspace(
            mesh_view,
            faces,
            focal,
            princpt,
            image_size,
            device=device,
        )
        rgb = mesh_rgb_from_normal_vis(
            normal_vis,
            mask,
            mesh_color=mesh_color,
            use_normal_shading=use_normal_shading,
            background_color=background_color,
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if draw_axes:
            bgr = _draw_origin_axes(bgr, mesh_view, focal, princpt)

        out_path = out_dir / f'{frame_id}.png'
        cv2.imwrite(str(out_path), bgr)
        written.append(out_path)
        print(f'  [{frame_id}] -> {out_path.name}')

    print('=' * 80)
    print(f'  Wrote {len(written)} frame(s)')
    print('=' * 80)
    return written


def _draw_origin_axes(
    bgr: np.ndarray,
    mesh_view: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    axis_len: Optional[float] = None,
) -> np.ndarray:
    """Draw XYZ axes at the pelvis (origin) for orientation QA."""
    if axis_len is None:
        extent = float(np.max(np.abs(mesh_view[:, :2]))) + 1e-6
        axis_len = 0.25 * extent

    # Origin in view cam is near (0,0,depth); recover from mesh mean z of near-pelvis.
    # Pelvis was at (0,0,0) in canon → after convert+push: (0,0,depth).
    depth = float(np.median(mesh_view[:, 2]))
    origin = np.array([0.0, 0.0, depth], dtype=np.float64)
    axes = {
        'X': (np.array([axis_len, 0.0, 0.0]), (0, 0, 255)),
        'Y': (np.array([0.0, axis_len, 0.0]), (0, 255, 0)),
        'Z': (np.array([0.0, 0.0, axis_len]), (255, 0, 0)),
    }

    def project(pt: np.ndarray) -> Tuple[int, int]:
        z = max(float(pt[2]), 1e-6)
        u = focal[0] * float(pt[0]) / z + princpt[0]
        v = focal[1] * float(pt[1]) / z + princpt[1]
        return int(round(u)), int(round(v))

    o = project(origin)
    out = bgr.copy()
    cv2.circle(out, o, 3, (255, 255, 255), -1)
    for _, (delta, color) in axes.items():
        tip = project(origin + delta)
        cv2.arrowedLine(out, o, tip, color, 2, tipLength=0.2)
    return out


def export_smplx_canon_mesh_video(
    data_dir: str,
    output_video: str,
    repo_root: str,
    *,
    num_frames: Optional[int] = None,
    fps: int = 10,
    device: str = 'cuda',
    image_size: Tuple[int, int] = (480, 832),
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    keep_frames: bool = False,
    draw_axes: bool = True,
) -> Path:
    """Render canonical meshes and encode an MP4."""
    prepared = resolve_data_dir(data_dir)
    video_path = Path(output_video)
    if not video_path.is_absolute():
        video_path = prepared / video_path
    ensure_dir(video_path.parent)

    frames_dir = video_path.parent / f'{video_path.stem}_frames'
    export_smplx_canon_mesh_frames(
        str(prepared),
        str(frames_dir),
        repo_root,
        num_frames=num_frames,
        device=device,
        image_size=image_size,
        mesh_color=mesh_color,
        use_normal_shading=use_normal_shading,
        background_color=(0, 0, 0),
        draw_axes=draw_axes,
    )

    if not images_to_video(str(frames_dir), str(video_path), fps=fps, pattern='*.png'):
        raise RuntimeError(f'Failed to encode video: {video_path}')

    if not keep_frames:
        for png in frames_dir.glob('*.png'):
            png.unlink()
        if frames_dir.is_dir() and not any(frames_dir.iterdir()):
            frames_dir.rmdir()

    print(f'Video: {video_path}')
    return video_path


class SMPLXCanonMeshVideoExporter:
    @classmethod
    def from_config(cls, config):
        from utils.config import Config

        if not isinstance(config, Config):
            config = Config(config)
        h = int(config.get('stage_1.rendering.image_height', 480))
        w = int(config.get('stage_1.rendering.image_width', 832))
        device = str(config.get('common.device', 'cuda'))
        # Fall back to CPU if CUDA requested but unavailable.
        try:
            import torch

            if device.startswith('cuda') and not torch.cuda.is_available():
                device = 'cpu'
        except Exception:
            pass
        return cls(
            repo_root=str(resolve_repo_root(config.get('stage_1.smplx.repo_root'))),
            fps=int(config.get('stage_1.rendering.fps', 10)),
            device=device,
            image_size=(h, w),
            mesh_color=tuple(
                int(x)
                for x in config.get(
                    'stage_1.smplx.visualization.mesh_color', [210, 175, 140]
                )
            ),
            use_normal_shading=bool(
                config.get('stage_1.smplx.visualization.normal_shading', True)
            ),
            draw_axes=bool(
                config.get('stage_1.smplx.canonicalize.viz_draw_axes', True)
            ),
        )

    def __init__(
        self,
        repo_root: str,
        fps: int = 10,
        device: str = 'cuda',
        image_size: Tuple[int, int] = (480, 832),
        mesh_color: Tuple[int, int, int] = (210, 175, 140),
        use_normal_shading: bool = True,
        draw_axes: bool = True,
    ):
        self.repo_root = repo_root
        self.fps = fps
        self.device = device
        self.image_size = image_size
        self.mesh_color = mesh_color
        self.use_normal_shading = use_normal_shading
        self.draw_axes = draw_axes

    def export(
        self,
        data_dir: str,
        output_video: Optional[str] = None,
        num_frames: Optional[int] = None,
        keep_frames: bool = False,
    ) -> Path:
        prepared = resolve_data_dir(data_dir)
        if output_video is None:
            output_video = str(prepared / 'smplx' / 'smplx_canon_mesh_preview.mp4')
        return export_smplx_canon_mesh_video(
            str(prepared),
            output_video,
            self.repo_root,
            num_frames=num_frames,
            fps=self.fps,
            device=self.device,
            image_size=self.image_size,
            mesh_color=self.mesh_color,
            use_normal_shading=self.use_normal_shading,
            keep_frames=keep_frames,
            draw_axes=self.draw_axes,
        )
