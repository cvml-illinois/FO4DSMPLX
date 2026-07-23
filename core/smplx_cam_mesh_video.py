"""Export pre-alignment SMPL-X mesh videos in the input-video camera space.

SMPLest-X write ``mesh_cam`` in each frame's estimation camera (virtual
intrinsics from the fit). This module renders those raw fits *before* Sim(3)
world alignment, using the per-frame estimation camera — not DPG
``global_camera.json`` extrinsics and not the arc target trajectory used for
final rendering.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.smplx_coords import load_smplx_frame
from core.smplx_mesh import (
    load_smplx_faces,
    render_smplx_depth_normal_camspace,
    render_smplx_mesh_rgb_camspace,
)
from core.smplx_paths import find_frame_source_image, resolve_data_dir, resolve_repo_root
from core.stage_1a_artifacts import smplx_output_path
from utils.file_io import ensure_dir, find_frame_dirs
from utils.video import images_to_video


def intrinsics_for_gt_focal_mesh(
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return focal/princpt for WHAC ``mesh_cam_gt_focal`` / SMPLest gt-focal meshes.

    WHAC adjusts meshes to the stitched video camera (``max(W,H)*24/35`` focal,
    principal point at the image center). The bbox-scaled ``focal`` / ``princpt``
    stored in ``*_smplx.npz`` target raw SMPLest virtual-camera outputs instead.
    """
    H, W = image_size
    scale = max(W, H) * 24.0 / 35.0
    focal = np.array([scale, scale], dtype=np.float64)
    princpt = np.array([W / 2.0, H / 2.0], dtype=np.float64)
    return focal, princpt


def image_size_from_smplx(
    smplx: dict,
    fallback: Tuple[int, int] = (480, 832),
) -> Tuple[int, int]:
    """Return (H, W) from an SMPL-X NPZ record."""
    if 'image_size' in smplx:
        size = np.asarray(smplx['image_size'], dtype=np.int64).reshape(-1)
        if size.size >= 2:
            return int(size[0]), int(size[1])
    return fallback


def projection_intrinsics_for_smplx_fit(
    smplx: dict,
    fallback_image_size: Tuple[int, int] = (480, 832),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (focal, princpt) for projecting ``mesh_cam`` / ``joints_cam``.

    WHAC writes ``smplx_mesh_cam_gt_focal`` meshes in the stitched-video camera
    (``max(W,H)*24/35`` focal, center principal point). Per-frame SMPLest-X uses
    bbox-remapped virtual intrinsics stored in the NPZ.
    """
    if str(smplx.get('source', '')) == 'whac':
        return intrinsics_for_gt_focal_mesh(
            image_size_from_smplx(smplx, fallback=fallback_image_size)
        )
    return (
        np.asarray(smplx['focal'], dtype=np.float64),
        np.asarray(smplx['princpt'], dtype=np.float64),
    )


def composite_mesh_on_image(
    background_bgr: np.ndarray,
    mesh_rgb: np.ndarray,
    mesh_mask: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Alpha-composite an RGB mesh render over a BGR background image."""
    bg = background_bgr.astype(np.float32)
    fg = cv2.cvtColor(mesh_rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
    mask = mesh_mask.astype(bool)
    if not mask.any():
        return background_bgr

    out = bg.copy()
    blend = np.clip(alpha, 0.0, 1.0)
    out[mask] = bg[mask] * (1.0 - blend) + fg[mask] * blend
    return np.clip(out, 0, 255).astype(np.uint8)


def export_smplx_cam_mesh_frames(
    data_dir: str,
    output_dir: str,
    repo_root: str,
    *,
    num_frames: Optional[int] = None,
    device: str = 'cuda',
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    background_color: Tuple[int, int, int] = (0, 0, 0),
    overlay_original: bool = False,
    overlay_alpha: float = 0.85,
) -> List[Path]:
    """Render raw ``mesh_cam`` fits to PNGs in each frame's estimation camera."""
    prepared = resolve_data_dir(data_dir)
    out_dir = Path(output_dir)
    ensure_dir(out_dir)

    frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
    fitted = [
        fid for fid in frame_ids
        if smplx_output_path(prepared, fid).is_file()
    ]
    if not fitted:
        raise RuntimeError(
            f'No SMPL-X fits found under {prepared}. '
            'Run SMPLest-X estimation first.'
        )

    faces = load_smplx_faces(repo_root)
    written: List[Path] = []

    print('=' * 80)
    print('SMPL-X pre-alignment camera-space mesh export')
    print('=' * 80)
    print(f'  Directory: {prepared}')
    print(f'  Frames: {len(fitted)}/{len(frame_ids)} fitted')
    print(f'  Overlay original: {overlay_original}')
    print(f'  Output: {out_dir}')
    print('=' * 80)

    for frame_id in fitted:
        smplx = load_smplx_frame(str(prepared), frame_id)
        if smplx is None or 'mesh_cam' not in smplx:
            print(f'  [{frame_id}] skip: missing mesh_cam')
            continue

        mesh_cam = np.asarray(smplx['mesh_cam'], dtype=np.float32)
        image_size = image_size_from_smplx(smplx)
        focal, princpt = projection_intrinsics_for_smplx_fit(
            smplx,
            fallback_image_size=image_size,
        )

        rgb = render_smplx_mesh_rgb_camspace(
            mesh_cam,
            faces,
            focal,
            princpt,
            image_size,
            device=device,
            mesh_color=mesh_color,
            use_normal_shading=use_normal_shading,
            background_color=background_color,
        )

        if overlay_original:
            _, _, mask = render_smplx_depth_normal_camspace(
                mesh_cam,
                faces,
                focal,
                princpt,
                image_size,
                device=device,
            )
            original = cv2.imread(str(find_frame_source_image(prepared, frame_id)))
            if original is None:
                raise FileNotFoundError(
                    f'Could not read source image for overlay: frame {frame_id}'
                )
            if original.shape[:2] != image_size:
                original = cv2.resize(
                    original,
                    (image_size[1], image_size[0]),
                    interpolation=cv2.INTER_AREA,
                )
            bgr = composite_mesh_on_image(original, rgb, mask, alpha=overlay_alpha)
        else:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        out_path = out_dir / f'{frame_id}.png'
        cv2.imwrite(str(out_path), bgr)
        written.append(out_path)
        print(f'  [{frame_id}] -> {out_path.name}')

    print('=' * 80)
    print(f'  Wrote {len(written)} frame(s)')
    print('=' * 80)
    return written


def export_smplx_cam_mesh_video(
    data_dir: str,
    output_video: str,
    repo_root: str,
    *,
    num_frames: Optional[int] = None,
    fps: int = 10,
    device: str = 'cuda',
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    overlay_original: bool = False,
    overlay_alpha: float = 0.85,
    keep_frames: bool = False,
) -> Path:
    """Render raw SMPL-X fits and encode an MP4 in input-video camera space."""
    prepared = resolve_data_dir(data_dir)
    video_path = Path(output_video)
    if not video_path.is_absolute():
        # Treat paths already rooted at prepared (e.g. outputs/prepared/scene/...) as absolute.
        try:
            rel = video_path.resolve().relative_to(Path(prepared).resolve())
            video_path = Path(prepared) / rel
        except ValueError:
            video_path = Path(prepared) / video_path
    ensure_dir(video_path.parent)

    # #region agent log
    try:
        import json, time
        _log = Path(__file__).resolve().parent.parent.parent / 'FreeOrbit4D' / '.cursor' / 'debug-dbc40a.log'
        with open(_log, 'a', encoding='utf-8') as _lf:
            _lf.write(json.dumps({
                'sessionId': 'dbc40a', 'runId': 'export', 'hypothesisId': 'H1',
                'location': 'smplx_cam_mesh_video.py:export_smplx_cam_mesh_video',
                'message': 'resolved preview output path',
                'data': {
                    'output_arg': output_video,
                    'prepared': str(prepared),
                    'resolved': str(video_path.resolve()),
                },
                'timestamp': int(time.time() * 1000),
            }) + '\n')
    except Exception:
        pass
    # #endregion

    frames_dir = video_path.parent / f'{video_path.stem}_frames'
    export_smplx_cam_mesh_frames(
        str(prepared),
        str(frames_dir),
        repo_root,
        num_frames=num_frames,
        device=device,
        mesh_color=mesh_color,
        use_normal_shading=use_normal_shading,
        background_color=(0, 0, 0),
        overlay_original=overlay_original,
        overlay_alpha=overlay_alpha,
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


class SMPLXCamMeshVideoExporter:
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
            overlay_original=config.get(
                'stage_1.smplx.visualization.overlay_original', False
            ),
            overlay_alpha=float(config.get(
                'stage_1.smplx.visualization.overlay_alpha', 0.85
            )),
        )

    def __init__(
        self,
        repo_root: str,
        fps: int = 10,
        device: str = 'cuda',
        mesh_color: Tuple[int, int, int] = (210, 175, 140),
        use_normal_shading: bool = True,
        overlay_original: bool = False,
        overlay_alpha: float = 0.85,
    ):
        self.repo_root = repo_root
        self.fps = fps
        self.device = device
        self.mesh_color = mesh_color
        self.use_normal_shading = use_normal_shading
        self.overlay_original = overlay_original
        self.overlay_alpha = overlay_alpha

    def export(
        self,
        data_dir: str,
        output_video: Optional[str] = None,
        num_frames: Optional[int] = None,
        keep_frames: bool = False,
    ) -> Path:
        prepared = resolve_data_dir(data_dir)
        if output_video is None:
            output_video = str(prepared / 'smplx' / 'smplx_cam_mesh_preview.mp4')
        return export_smplx_cam_mesh_video(
            str(prepared),
            output_video,
            self.repo_root,
            num_frames=num_frames,
            fps=self.fps,
            device=self.device,
            mesh_color=self.mesh_color,
            use_normal_shading=self.use_normal_shading,
            overlay_original=self.overlay_original,
            overlay_alpha=self.overlay_alpha,
            keep_frames=keep_frames,
        )
