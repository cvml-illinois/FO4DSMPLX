"""Build geometry-complete per-frame FG proxies from aligned SMPL-X world meshes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.smplx_alignment import smplx_world_npz_path
from core.smplx_coords import load_frame_camera, project_points, world_to_cam
from core.smplx_mesh import load_smplx_faces, sample_mesh_surface
from core.smplx_paths import find_frame_source_image, resolve_data_dir, resolve_repo_root
from utils.file_io import ensure_dir, find_frame_dirs


def smplx_proxy_npz_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'pointcloud' / f'{frame_id}_foreground_smplx_proxy.npz'


def smplx_proxy_ply_path(data_dir: Path, frame_id: str) -> Path:
    return data_dir / frame_id / 'pointcloud' / f'{frame_id}_foreground_smplx_proxy.ply'


def write_proxy_ply(points: np.ndarray, colors: np.ndarray, output_path: Path) -> None:
    """Export a colored point cloud PLY for debugging."""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    colors_f = np.asarray(colors, dtype=np.float64)
    if colors_f.max() > 1.0:
        colors_f = colors_f / 255.0
    pcd.colors = o3d.utility.Vector3dVector(colors_f)
    ensure_dir(output_path.parent)
    o3d.io.write_point_cloud(str(output_path), pcd)


def densify_mesh_points(mesh_world: np.ndarray,
                        faces: np.ndarray,
                        *,
                        surface_samples: int = 0,
                        include_vertices: bool = True,
                        seed: int = 0) -> Tuple[np.ndarray, int, int]:
    """Combine mesh vertices with optional uniform surface samples."""
    mesh_world = np.asarray(mesh_world, dtype=np.float32)
    parts: List[np.ndarray] = []
    num_vertices = len(mesh_world)
    num_surface = 0

    if include_vertices and num_vertices > 0:
        parts.append(mesh_world)

    if surface_samples > 0 and len(faces) > 0:
        surface_pts = sample_mesh_surface(
            mesh_world,
            faces,
            num_samples=int(surface_samples),
            seed=seed,
        )
        num_surface = len(surface_pts)
        parts.append(surface_pts)

    if not parts:
        return mesh_world, num_vertices, num_surface

    return np.vstack(parts).astype(np.float32), num_vertices, num_surface


def color_vertices_from_image(
    mesh_world: np.ndarray,
    extrinsic_w2c: np.ndarray,
    intrinsic: np.ndarray,
    image_path: Path,
    image_size: Tuple[int, int],
    default_color: Tuple[int, int, int] = (190, 165, 145),
) -> np.ndarray:
    """Sample RGB vertex colors by projecting world-space mesh into the input image."""
    mesh_cam = world_to_cam(mesh_world, extrinsic_w2c)
    pixels = project_points(mesh_cam, intrinsic)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f'Could not read image for vertex colors: {image_path}')

    h, w = image_size
    colors = np.zeros((len(mesh_world), 3), dtype=np.uint8)
    default = np.array(default_color, dtype=np.uint8)
    for i, (u, v) in enumerate(pixels):
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            colors[i] = img[vi, ui, ::-1]
        else:
            colors[i] = default
    return colors


def build_frame_proxy(
    data_dir: str,
    frame_id: str,
    *,
    default_color: Tuple[int, int, int] = (190, 165, 145),
    surface_samples: int = 80000,
    include_vertices: bool = True,
    export_debug_ply: bool = True,
    repo_root: Optional[str] = None,
    seed: int = 0,
) -> Path:
    """Materialize one frame's FG proxy NPZ from its aligned SMPL-X world mesh."""
    prepared = resolve_data_dir(data_dir)
    world_npz = smplx_world_npz_path(prepared, frame_id)
    if not world_npz.is_file():
        raise FileNotFoundError(f'Missing aligned SMPL-X world mesh: {world_npz}')

    world = np.load(world_npz, allow_pickle=True)
    mesh_world = np.asarray(world['mesh_world'], dtype=np.float32)

    num_vertices = len(mesh_world)
    num_surface = 0
    if surface_samples > 0 and repo_root is not None:
        faces = load_smplx_faces(repo_root)
        proxy_points, num_vertices, num_surface = densify_mesh_points(
            mesh_world,
            faces,
            surface_samples=surface_samples,
            include_vertices=include_vertices,
            seed=seed,
        )
    else:
        proxy_points = mesh_world

    extrinsic, intrinsic, image_size = load_frame_camera(str(prepared), frame_id)
    image_path = find_frame_source_image(prepared, frame_id)
    colors = color_vertices_from_image(
        proxy_points,
        extrinsic,
        intrinsic,
        image_path,
        image_size,
        default_color=default_color,
    )
    view_indices = np.full(len(proxy_points), -1, dtype=np.int32)

    out_path = smplx_proxy_npz_path(prepared, frame_id)
    ensure_dir(out_path.parent)
    np.savez(
        str(out_path),
        points=proxy_points,
        colors=colors,
        view_indices=view_indices,
        source='smplx_world_dense' if num_surface > 0 else 'smplx_world',
        frame_id=frame_id,
        num_vertices=num_vertices,
        num_surface_samples=num_surface,
        surface_samples=surface_samples,
    )

    if export_debug_ply:
        ply_path = smplx_proxy_ply_path(prepared, frame_id)
        write_proxy_ply(proxy_points, colors, ply_path)

    return out_path


@dataclass
class SmplxProxyBuildResult:
    frame_id: str
    num_points: int
    output_path: Path


class SmplxProxyBuilder:
    """Replace partial DPG foreground with dense SMPL-X world mesh points."""

    def __init__(self,
                 default_color: Tuple[int, int, int] = (190, 165, 145),
                 surface_samples: int = 80000,
                 include_vertices: bool = True,
                 export_debug_ply: bool = True,
                 repo_root: Optional[str] = None):
        self.default_color = default_color
        self.surface_samples = int(surface_samples)
        self.include_vertices = bool(include_vertices)
        self.export_debug_ply = bool(export_debug_ply)
        self.repo_root = repo_root

    @classmethod
    def from_config(cls, config):
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        color = config.get('stage_1.smplx.proxy.default_color', [190, 165, 145])
        repo_root = str(resolve_repo_root(
            config.get(
                'stage_1.smplx.repo_root',
                Path(__file__).resolve().parent.parent / 'third_party' / 'SMPLest-X',
            )
        ))
        return cls(
            default_color=tuple(int(x) for x in color),
            surface_samples=int(config.get('stage_1.smplx.proxy.surface_samples', 80000)),
            include_vertices=bool(config.get('stage_1.smplx.proxy.include_vertices', True)),
            export_debug_ply=bool(config.get('stage_1.smplx.proxy.export_debug_ply', True)),
            repo_root=repo_root,
        )

    def build_all_frames(
        self,
        data_dir: str,
        num_frames: Optional[int] = None,
    ) -> List[SmplxProxyBuildResult]:
        prepared = resolve_data_dir(data_dir)
        frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
        fitted = [
            fid for fid in frame_ids
            if smplx_world_npz_path(prepared, fid).is_file()
        ]
        results: List[SmplxProxyBuildResult] = []
        failures: List[str] = []

        print('=' * 80)
        print('Step 1.2c: Build SMPL-X geometry-complete FG proxy')
        print('=' * 80)
        print(f'  Directory: {prepared}')
        print(f'  Scene frames: {len(frame_ids)}')
        print(f'  SMPL-X world: {len(fitted)}')
        print(f'  Surface samples: {self.surface_samples} (include_vertices={self.include_vertices})')
        print('=' * 80)

        for frame_id in fitted:
            try:
                out_path = build_frame_proxy(
                    str(prepared),
                    frame_id,
                    default_color=self.default_color,
                    surface_samples=self.surface_samples,
                    include_vertices=self.include_vertices,
                    export_debug_ply=self.export_debug_ply,
                    repo_root=self.repo_root,
                    seed=int(frame_id),
                )
                data = np.load(out_path)
                n_pts = len(data['points'])
                n_verts = int(data['num_vertices']) if 'num_vertices' in data else n_pts
                n_surf = int(data['num_surface_samples']) if 'num_surface_samples' in data else 0
                results.append(SmplxProxyBuildResult(frame_id, n_pts, out_path))
                print(
                    f'  [{frame_id}] {n_pts} points '
                    f'({n_verts} verts + {n_surf} surface) -> {out_path.name}'
                )
            except Exception as exc:
                failures.append(f'{frame_id}: {exc}')
                print(f'  [{frame_id}] FAILED: {exc}')

        print('=' * 80)
        print(
            f'  Built proxy: {len(results)}/{len(fitted)} fitted frame(s) '
            f'({len(frame_ids)} scene frames total)'
        )
        if failures:
            print(f'  Failures: {len(failures)}')
            for msg in failures[:10]:
                print(f'    - {msg}')
        print('=' * 80)

        if not results:
            raise RuntimeError('SMPL-X proxy build failed for all fitted frames.')
        return results
