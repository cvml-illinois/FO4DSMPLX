"""SMPL-X mesh sampling, overlay, and PyTorch3D depth/normal rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from core.smplx_coords import cam_to_world, load_smplx_frame
from core.smplx_paths import resolve_repo_root

try:
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (
        MeshRasterizer,
        RasterizationSettings,
        PerspectiveCameras,
    )
    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False


_J_REGRESSOR_CACHE: Dict[str, np.ndarray] = {}
_FACES_CACHE: Dict[str, np.ndarray] = {}


def load_smplx_j_regressor(repo_root: str) -> np.ndarray:
    """Load SMPL-X joint regressor (joints x vertices) from the SMPLest-X bundle."""
    root = str(resolve_repo_root(repo_root))
    if root in _J_REGRESSOR_CACHE:
        return _J_REGRESSOR_CACHE[root]

    import smplx as smplx_lib

    human_model_path = resolve_repo_root(repo_root) / 'human_models' / 'human_model_files'
    layer = smplx_lib.create(
        str(human_model_path),
        'smplx',
        gender='NEUTRAL',
        use_pca=False,
        use_face_contour=True,
        create_global_orient=False,
        create_body_pose=False,
        create_left_hand_pose=False,
        create_right_hand_pose=False,
        create_jaw_pose=False,
        create_leye_pose=False,
        create_reye_pose=False,
        create_betas=False,
        create_expression=False,
        create_transl=False,
        ext='pkl',
    )
    regressor = layer.J_regressor
    if hasattr(regressor, 'detach'):
        regressor = regressor.detach().cpu().numpy()
    else:
        regressor = np.asarray(regressor, dtype=np.float64)
    _J_REGRESSOR_CACHE[root] = regressor
    return regressor


def load_smplx_faces(repo_root: str) -> np.ndarray:
    """Load SMPL-X face indices from the SMPLest-X human model bundle."""
    import pickle

    root = str(resolve_repo_root(repo_root))
    if root in _FACES_CACHE:
        return _FACES_CACHE[root]

    face_path = resolve_repo_root(repo_root) / 'human_models' / 'human_model_files' / 'smplx' / 'SMPLX_NEUTRAL.pkl'
    if not face_path.exists():
        raise FileNotFoundError(
            f'SMPL-X model file not found: {face_path}. '
            'Register at https://smpl-x.is.tue.mpg.de/ and run download_smplx_checkpoints.sh'
        )

    with open(face_path, 'rb') as f:
        model = pickle.load(f, encoding='latin1')
    faces = np.asarray(model['f'], dtype=np.int64)
    _FACES_CACHE[root] = faces
    return faces


def smplx_mesh_to_world(data_dir: str, frame_id: str, extrinsic_w2c: np.ndarray) -> Optional[np.ndarray]:
    """Return SMPL-X mesh vertices in DPG/world space."""
    smplx = load_smplx_frame(data_dir, frame_id)
    if smplx is None:
        return None
    return cam_to_world(smplx['mesh_cam'], extrinsic_w2c)


def smplx_joints_to_world(data_dir: str, frame_id: str, extrinsic_w2c: np.ndarray) -> Optional[np.ndarray]:
    smplx = load_smplx_frame(data_dir, frame_id)
    if smplx is None:
        return None
    return cam_to_world(smplx['joints_cam'], extrinsic_w2c)


def sample_mesh_surface(vertices: np.ndarray,
                        faces: np.ndarray,
                        num_samples: int = 8000,
                        seed: int = 0) -> np.ndarray:
    """Uniformly sample points on an SMPL-X mesh surface."""
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, num_samples, seed=seed)
    return pts.astype(np.float32)


def overlay_smplx_on_pointcloud(fg_points: np.ndarray,
                                fg_colors: np.ndarray,
                                smplx_points: np.ndarray,
                                smplx_colors: Optional[np.ndarray] = None,
                                distance_threshold: float = 0.015,
                                smplx_only_fill: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Merge SMPL-X surface samples with a foreground point cloud.

    When smplx_only_fill=True, keep original FG points and add SMPL-X samples
    only where they are farther than distance_threshold from existing FG points.
    """
    if smplx_colors is None:
        smplx_colors = np.full((len(smplx_points), 3), 180, dtype=np.uint8)

    if len(fg_points) == 0:
        return smplx_points.astype(np.float32), smplx_colors.astype(np.uint8)

    if not smplx_only_fill:
        merged_points = np.vstack([fg_points, smplx_points])
        merged_colors = np.vstack([
            fg_colors if fg_colors.max() > 1 else (fg_colors * 255).astype(np.uint8),
            smplx_colors,
        ])
        return merged_points.astype(np.float32), merged_colors.astype(np.uint8)

    try:
        import open3d as o3d

        fg_pcd = o3d.geometry.PointCloud()
        fg_pcd.points = o3d.utility.Vector3dVector(fg_points)
        kdtree = o3d.geometry.KDTreeFlann(fg_pcd)

        keep = []
        for pt in smplx_points:
            _, idx, dist2 = kdtree.search_knn_vector_3d(pt, 1)
            if len(idx) == 0 or dist2[0] > distance_threshold ** 2:
                keep.append(True)
            else:
                keep.append(False)
        keep = np.array(keep, dtype=bool)
    except Exception:
        keep = np.ones(len(smplx_points), dtype=bool)

    fill_points = smplx_points[keep]
    fill_colors = smplx_colors[keep]

    fg_colors_u8 = fg_colors if fg_colors.max() > 1 else (fg_colors * 255).astype(np.uint8)
    merged_points = np.vstack([fg_points, fill_points])
    merged_colors = np.vstack([fg_colors_u8, fill_colors])
    return merged_points.astype(np.float32), merged_colors.astype(np.uint8)


def smplest_intrinsics_to_pytorch3d_k(
    focal: np.ndarray,
    princpt: np.ndarray,
    image_shape: Tuple[int, int],
    device: str = 'cuda',
) -> torch.Tensor:
    """Convert SMPLest/WHAC virtual-camera intrinsics to PyTorch3D ``K`` (4x4).

    Matches ``update_intrinsics_from_bbox`` in WHAC's renderer for a full-frame
    bbox so ``mesh_cam`` vertices rasterize in the correct screen space.
    """
    H, W = image_shape
    focal = np.asarray(focal, dtype=np.float64).reshape(-1)
    princpt = np.asarray(princpt, dtype=np.float64).reshape(-1)
    px = float(W - princpt[0])
    py = float(H - princpt[1])

    k = torch.zeros((1, 4, 4), device=device, dtype=torch.float32)
    k[0, 0, 0] = float(focal[0])
    k[0, 1, 1] = float(focal[1])
    k[0, 0, 2] = px
    k[0, 1, 2] = py
    k[0, 2, 2] = 0.0
    k[0, 2, 3] = 1.0
    k[0, 3, 2] = 1.0
    return k


def render_smplx_depth_normal_camspace(
    mesh_cam: np.ndarray,
    faces: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    image_shape: Tuple[int, int],
    device: str = 'cuda',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize ``mesh_cam`` using SMPLest virtual-camera intrinsics."""
    if not HAS_PYTORCH3D:
        raise ImportError('PyTorch3D is required for SMPL-X mesh rendering')

    H, W = image_shape
    mesh_cam = np.asarray(mesh_cam, dtype=np.float32)
    verts = torch.from_numpy(mesh_cam).to(device=device, dtype=torch.float32)
    faces_t = torch.from_numpy(np.asarray(faces, dtype=np.int64)).to(device)
    meshes = Meshes(verts=[verts], faces=[faces_t])

    identity_r = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    zero_t = torch.zeros(1, 3, device=device, dtype=torch.float32)
    k = smplest_intrinsics_to_pytorch3d_k(focal, princpt, image_shape, device=device)

    cameras = PerspectiveCameras(
        device=device,
        R=identity_r.mT,
        T=zero_t,
        K=k,
        in_ndc=False,
        image_size=[(H, W)],
    )

    raster_settings = RasterizationSettings(
        image_size=(H, W),
        blur_radius=0.0,
        faces_per_pixel=1,
        bin_size=0,
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(meshes)

    depth = fragments.zbuf[0, ..., 0].detach().cpu().numpy()
    pix_to_face = fragments.pix_to_face[0, ..., 0].detach().cpu().numpy()

    v0 = verts[faces_t[:, 0]]
    v1 = verts[faces_t[:, 1]]
    v2 = verts[faces_t[:, 2]]
    face_normals = torch.nn.functional.normalize(torch.cross(v1 - v0, v2 - v0, dim=1), dim=1)
    face_normals_np = face_normals.detach().cpu().numpy()

    normal_map = np.zeros((H, W, 3), dtype=np.float32)
    mask = pix_to_face >= 0
    if mask.any():
        face_ids = pix_to_face[mask].astype(np.int64)
        normal_map[mask] = face_normals_np[face_ids]

    normal_vis = ((normal_map + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    depth_out = depth.astype(np.float32)
    mask_u8 = mask.astype(np.uint8)

    # WHAC flips both image axes after PyTorch3D rendering.
    depth_out = np.flip(np.flip(depth_out, axis=0), axis=1)
    normal_vis = np.flip(np.flip(normal_vis, axis=0), axis=1)
    mask_u8 = np.flip(np.flip(mask_u8, axis=0), axis=1)
    return depth_out, normal_vis, mask_u8


def mesh_rgb_from_normal_vis(
    normal_vis: np.ndarray,
    mask: np.ndarray,
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    background_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Build an RGB mesh image from a rasterized normal map and mask."""
    H, W = normal_vis.shape[:2]
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = np.array(background_color, dtype=np.uint8)
    mask_bool = np.asarray(mask, dtype=bool)
    if not mask_bool.any():
        return rgb

    base = np.array(mesh_color, dtype=np.float32)
    if use_normal_shading:
        normals = (normal_vis.astype(np.float32) / 255.0) * 2.0 - 1.0
        shade = 0.45 + 0.55 * np.clip(normals[..., 2], 0.0, 1.0)
        shaded = (base.reshape(1, 1, 3) * shade[..., None]).clip(0, 255)
        rgb[mask_bool] = shaded[mask_bool].astype(np.uint8)
    else:
        rgb[mask_bool] = base.astype(np.uint8)
    return rgb


def render_smplx_mesh_rgb_camspace(
    mesh_cam: np.ndarray,
    faces: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    image_shape: Tuple[int, int],
    device: str = 'cuda',
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
    background_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Rasterize raw ``mesh_cam`` with SMPLest/WHAC virtual-camera intrinsics."""
    depth, normal_vis, mask = render_smplx_depth_normal_camspace(
        mesh_cam, faces, focal, princpt, image_shape, device=device
    )
    return mesh_rgb_from_normal_vis(
        normal_vis,
        mask,
        mesh_color=mesh_color,
        use_normal_shading=use_normal_shading,
        background_color=background_color,
    )


def render_smplx_mesh_rgb_and_mask_camspace(
    mesh_cam: np.ndarray,
    faces: np.ndarray,
    focal: np.ndarray,
    princpt: np.ndarray,
    image_shape: Tuple[int, int],
    device: str = 'cuda',
    mesh_color: Tuple[int, int, int] = (210, 175, 140),
    use_normal_shading: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize ``mesh_cam`` once and return RGB + boolean foreground mask."""
    _, normal_vis, mask = render_smplx_depth_normal_camspace(
        mesh_cam, faces, focal, princpt, image_shape, device=device
    )
    rgb = mesh_rgb_from_normal_vis(
        normal_vis,
        mask,
        mesh_color=mesh_color,
        use_normal_shading=use_normal_shading,
    )
    return rgb, mask.astype(bool)


def load_aligned_world_mesh_geometry(
    data_dir: Union[str, Path],
    frame_id: str,
    *,
    repo_root: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load the final aligned world mesh used for depth rendering.

    Vertices come from ``{frame}_smplx_world.npz`` ``mesh_world`` (canonical,
    same source as ``core.rendering.load_smplx_world_mesh``). Faces come from
    the co-exported PLY when present, otherwise from the SMPL-X model.
    Falls back to PLY vertices only if the NPZ is missing.
    """
    from core.smplx_alignment import smplx_world_npz_path, smplx_world_ply_path

    prepared = Path(data_dir)
    npz_path = smplx_world_npz_path(prepared, frame_id)
    ply_path = smplx_world_ply_path(prepared, frame_id)

    faces: Optional[np.ndarray] = None
    ply_vertices: Optional[np.ndarray] = None
    if ply_path.is_file():
        import trimesh

        mesh = trimesh.load(str(ply_path), process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        ply_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int32)

    if npz_path.is_file():
        data = np.load(npz_path)
        if 'mesh_world' not in data.files:
            return None
        vertices = np.asarray(data['mesh_world'], dtype=np.float64)
    elif ply_vertices is not None:
        vertices = ply_vertices
    else:
        return None

    if faces is None:
        if repo_root is None:
            candidate = Path(__file__).resolve().parents[1] / 'third_party' / 'SMPLest-X'
            repo_root = str(candidate)
        faces = np.asarray(load_smplx_faces(repo_root), dtype=np.int32)

    return vertices, faces


def render_smplx_depth_normal(vertices_world: np.ndarray,
                            faces: np.ndarray,
                            extrinsic_w2c: np.ndarray,
                            intrinsic: np.ndarray,
                            image_shape: Tuple[int, int],
                            device: str = 'cuda') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize SMPL-X mesh depth and camera-space normals.

    World-space vertices are passed to PyTorch3D with the same OpenCV→P3D
    camera conversion used by BG point splatting. Do not pre-multiply W2C
    into the vertices — that double-applies the extrinsic and misplaces FG.

    Returns:
        depth_map (H, W), normal_map (H, W, 3) in [0, 255], mask (H, W)
    """
    if not HAS_PYTORCH3D:
        raise ImportError('PyTorch3D is required for SMPL-X mesh rendering')

    H, W = image_shape
    vertices_world = np.asarray(vertices_world, dtype=np.float32)
    extrinsic_w2c = np.asarray(extrinsic_w2c, dtype=np.float32)
    intrinsic = np.asarray(intrinsic, dtype=np.float32)

    # Keep vertices in world space (matches point-splat path in rendering.py).
    verts_world = torch.from_numpy(vertices_world).to(device=device, dtype=torch.float32)
    faces_t = torch.from_numpy(np.asarray(faces, dtype=np.int64)).to(device)

    meshes = Meshes(verts=[verts_world], faces=[faces_t])

    R_cv = torch.from_numpy(extrinsic_w2c[:3, :3]).to(device=device, dtype=torch.float32)
    T_cv = torch.from_numpy(extrinsic_w2c[:3, 3]).to(device=device, dtype=torch.float32)
    flip = torch.tensor([[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]], device=device, dtype=torch.float32)
    R_p3d = flip @ R_cv
    T_p3d = flip @ T_cv

    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])

    cameras = PerspectiveCameras(
        device=device,
        R=R_p3d.T.unsqueeze(0),
        T=T_p3d.unsqueeze(0),
        focal_length=torch.tensor([[fx, fy]], device=device, dtype=torch.float32),
        principal_point=torch.tensor([[cx, cy]], device=device, dtype=torch.float32),
        in_ndc=False,
        image_size=[(H, W)],
    )

    raster_settings = RasterizationSettings(
        image_size=(H, W),
        blur_radius=0.0,
        faces_per_pixel=1,
        bin_size=0,
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(meshes)

    depth = fragments.zbuf[0, ..., 0].detach().cpu().numpy()
    pix_to_face = fragments.pix_to_face[0, ..., 0].detach().cpu().numpy()

    # Normals in OpenCV camera space (for shading); raster uses world+P3D camera.
    verts_cam = verts_world @ R_cv.T + T_cv
    v0 = verts_cam[faces_t[:, 0]]
    v1 = verts_cam[faces_t[:, 1]]
    v2 = verts_cam[faces_t[:, 2]]
    face_normals = torch.nn.functional.normalize(torch.cross(v1 - v0, v2 - v0, dim=1), dim=1)
    face_normals_np = face_normals.detach().cpu().numpy()

    normal_map = np.zeros((H, W, 3), dtype=np.float32)
    mask = pix_to_face >= 0
    if mask.any():
        face_ids = pix_to_face[mask].astype(np.int64)
        normal_map[mask] = face_normals_np[face_ids]

    # Map normals from [-1, 1] to [0, 255] for visualization/storage.
    normal_vis = ((normal_map + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    depth_out = depth.astype(np.float32)
    return depth_out, normal_vis, mask.astype(np.uint8)


def render_smplx_mesh_frame(vertices_world: np.ndarray,
                            faces: np.ndarray,
                            extrinsic_w2c: np.ndarray,
                            intrinsic: np.ndarray,
                            image_shape: Tuple[int, int],
                            device: str = 'cuda',
                            mesh_color: Tuple[int, int, int] = (210, 175, 140),
                            use_normal_shading: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize SMPL-X mesh once; return depth, RGB, and silhouette mask."""
    depth, normal_vis, mask = render_smplx_depth_normal(
        vertices_world, faces, extrinsic_w2c, intrinsic, image_shape, device=device
    )
    rgb = mesh_rgb_from_normal_vis(
        normal_vis,
        mask,
        mesh_color=mesh_color,
        use_normal_shading=use_normal_shading,
    )
    return depth, rgb, mask.astype(bool)


def render_smplx_mesh_rgb(vertices_world: np.ndarray,
                          faces: np.ndarray,
                          extrinsic_w2c: np.ndarray,
                          intrinsic: np.ndarray,
                          image_shape: Tuple[int, int],
                          device: str = 'cuda',
                          mesh_color: Tuple[int, int, int] = (210, 175, 140),
                          use_normal_shading: bool = True,
                          background_color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Rasterize an SMPL-X mesh into an RGB image on a solid background."""
    depth, normal_vis, mask = render_smplx_depth_normal(
        vertices_world, faces, extrinsic_w2c, intrinsic, image_shape, device=device
    )
    H, W = image_shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = np.array(background_color, dtype=np.uint8)
    mask_bool = mask.astype(bool)
    if not mask_bool.any():
        return rgb

    base = np.array(mesh_color, dtype=np.float32)
    if use_normal_shading:
        normals = (normal_vis.astype(np.float32) / 255.0) * 2.0 - 1.0
        shade = 0.45 + 0.55 * np.clip(normals[..., 2], 0.0, 1.0)
        shaded = (base.reshape(1, 1, 3) * shade[..., None]).clip(0, 255)
        rgb[mask_bool] = shaded[mask_bool].astype(np.uint8)
    else:
        rgb[mask_bool] = base.astype(np.uint8)
    return rgb


def build_smplx_overlay_for_frame(data_dir: str,
                                  frame_id: str,
                                  extrinsic_w2c: np.ndarray,
                                  faces: np.ndarray,
                                  num_samples: int = 8000,
                                  seed: int = 0) -> Optional[np.ndarray]:
    """Sample SMPL-X mesh surface points in world space for overlay."""
    mesh_world = smplx_mesh_to_world(data_dir, frame_id, extrinsic_w2c)
    if mesh_world is None:
        return None
    return sample_mesh_surface(mesh_world, faces, num_samples=num_samples, seed=seed)
