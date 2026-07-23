"""Point cloud generation module (reconstruction foreground + DPG background)."""

import json
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from tqdm import tqdm

from core.reconstruction.factory import create_reconstruction_backend
from core.reconstruction.monocular_factory import create_monocular_lifting_backend
from core.reconstruction.backends.base import ReconstructionBackend
from core.reconstruction.postprocess import resize_reconstruction_to_original
from core.reconstruction.omega_official import (
    OmegaOfficialFilterConfig,
    apply_depth_edge_to_confidence,
    filter_scene_arrays,
)
from utils.depth import backproject_depth_to_points_batch
from utils.file_io import find_frame_dirs, ensure_dir
from core.fg_bg_split import FgBgSplitConfig, split_fg_bg, world_points_to_camera_z


def _confidence_percentile_threshold(confidences: np.ndarray, percentile: float) -> float:
    """Return confidence cutoff; percentile=0 disables filtering."""
    if percentile == 0.0:
        return 0.0
    confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)
    if confidences.size == 0:
        return 0.0
    return float(np.percentile(confidences, percentile))


def _confidence_pass_mask(
    confidences: np.ndarray,
    region_mask: np.ndarray,
    percentile: float,
) -> np.ndarray:
    """Pixels in region_mask that pass the percentile confidence filter."""
    region_mask = np.asarray(region_mask, dtype=bool)
    if not region_mask.any():
        return region_mask.copy()
    threshold = _confidence_percentile_threshold(confidences[region_mask], percentile)
    return region_mask & (confidences >= threshold) & (confidences > 1e-5)


def _fg_depth_mad_keep_mask(
    z_cam: np.ndarray,
    fg_mask: np.ndarray,
    mad_k: float,
) -> Tuple[np.ndarray, float, float, float]:
    """Keep FG pixels that are not MAD depth outliers (near or far).

    Uses median camera-Z of FG pixels and MAD; removes points outside
    ``[median - mad_k * 1.4826 * MAD, median + mad_k * 1.4826 * MAD]``.

    Returns:
        (keep_mask, z_median, z_near_threshold, z_far_threshold)
    """
    fg_mask = np.asarray(fg_mask, dtype=bool)
    z_cam = np.asarray(z_cam, dtype=np.float64)
    if not fg_mask.any():
        return fg_mask.copy(), float('nan'), float('nan'), float('nan')

    z_fg = z_cam[fg_mask]
    valid = np.isfinite(z_fg)
    if valid.sum() < 2:
        return fg_mask.copy(), float('nan'), float('nan'), float('nan')

    z_valid = z_fg[valid]
    z_median = float(np.median(z_valid))
    mad = float(np.median(np.abs(z_valid - z_median)))
    if mad < 1e-12:
        std = float(np.std(z_valid))
        if std < 1e-12:
            # Nearly constant depths — keep all finite FG pixels.
            keep = fg_mask & np.isfinite(z_cam)
            return keep, z_median, float('-inf'), float('inf')
        scale = std
    else:
        scale = 1.4826 * mad

    half = float(mad_k) * scale
    z_near = z_median - half
    z_far = z_median + half
    keep = (
        fg_mask
        & np.isfinite(z_cam)
        & (z_cam >= z_near)
        & (z_cam <= z_far)
    )
    return keep, z_median, z_near, z_far


def reconstruction_preprocess_params_from_config(
    config,
    *,
    for_background: bool = False,
) -> Tuple[int, int]:
    """Return (target_long_edge, divisor) for foreground or monocular lifting.

    Foreground uses the active reconstruction backend (518/14 VGGT, 512/16 Omega).
    Background uses ``stage_1.background.lifting_backend``:
      - page4d_dpg: divisor 14 (PAGE-4D patch size)
      - vggt_omega: divisor 16 (Omega patch size)

    Explicit stage_1.background.target_long_edge / divisor override both.
    """
    from utils.config import Config
    if not isinstance(config, Config):
        config = Config(config)

    if for_background:
        lifting_backend = config.get('stage_1.background.lifting_backend', 'page4d_dpg')
        bg_edge = config.get('stage_1.background.target_long_edge')
        bg_div = config.get('stage_1.background.divisor')

        if lifting_backend == 'vggt_omega':
            default_edge = int(config.get('stage_1.background.vggt_omega.image_resolution', 512))
            default_div = int(config.get('stage_1.background.vggt_omega.patch_size', 16))
            edge = int(bg_edge) if bg_edge is not None else default_edge
            div = int(bg_div) if bg_div is not None else default_div
            if edge % div != 0:
                raise ValueError(
                    f'VGGT-Omega lifting target_long_edge ({edge}) must be divisible by '
                    f'patch size ({div}).'
                )
            return edge, div

        backend_name = config.get('stage_1.foreground.reconstruction_backend', 'vggt')
        if backend_name == 'vggt_omega':
            fg_edge = int(config.get('stage_1.foreground.vggt_omega.image_resolution', 512))
        else:
            fg_edge = int(config.get('stage_1.foreground.target_long_edge', 518))
        edge = int(bg_edge) if bg_edge is not None else fg_edge
        div = int(bg_div) if bg_div is not None else 14
        if div % 14 != 0:
            raise ValueError(
                f'Page-4D DPG requires padded dimensions divisible by patch size 14; '
                f'got divisor={div}. Set stage_1.background.divisor to 14.'
            )
        return edge, div

    backend_name = config.get('stage_1.foreground.reconstruction_backend', 'vggt')
    if backend_name == 'vggt_omega':
        fg_edge = int(config.get('stage_1.foreground.vggt_omega.image_resolution', 512))
        fg_div = int(config.get('stage_1.foreground.vggt_omega.patch_size', 16))
    else:
        fg_edge = int(config.get('stage_1.foreground.target_long_edge', 518))
        fg_div = int(config.get('stage_1.foreground.divisor', 14))

    return fg_edge, fg_div


class ForegroundPointCloudGenerator:
    """Foreground point cloud generator using a feed-forward reconstruction backend."""
    
    def __init__(self, 
                 device: str = 'cuda',
                 target_long_edge: int = 518,
                 divisor: int = 14,
                 reconstruction_backend: Optional[ReconstructionBackend] = None):
        """
        Args:
            device: Compute device.
            target_long_edge: Target size for the long edge (backend-specific default).
            divisor: Size must be divisible by this value (VGGT: 14, Omega: 16).
            reconstruction_backend: Optional pre-built backend instance.
        """
        self.device = device
        self.target_long_edge = target_long_edge
        self.divisor = divisor
        self.backend = reconstruction_backend
        self.model = None  # legacy alias for backend.model when using VGGT
    
    def load_model(self):
        """Load reconstruction backend."""
        if self.backend is None:
            raise RuntimeError('Backend not configured; use from_config() or pass reconstruction_backend')
        self.backend.load()
        self.model = getattr(self.backend, 'model', None)
        return self.backend
    
    def process_frame(self, 
                     frame_id: str,
                     image_paths: List[str],
                     mask_paths: List[str],
                     output_dir: str) -> Dict:
        """Process a single frame to generate 5-view point cloud and mapping.
        
        Args:
            frame_id: Frame ID.
            image_paths: List of 5 view image paths.
            mask_paths: List of 5 view mask paths.
            output_dir: Output directory.
        
        Returns:
            Result dict with frame_id, num_points, output_dir.
        """
        if self.backend is None:
            self.load_model()

        preprocess = self.backend.preprocess(image_paths, mask_paths)
        recon = self.backend.infer(preprocess)
        resized = resize_reconstruction_to_original(recon, preprocess)

        H_orig, W_orig = resized.original_size
        pad_top, _, pad_left, _ = preprocess.pad_coords[0].tolist()
        H_scaled, W_scaled = preprocess.scaled_sizes[0].tolist()

        world_points_orig = resized.pointmaps
        conf_orig = resized.point_confidences

        images_padded = preprocess.images_padded
        masks_padded = preprocess.masks_padded
        images_scaled = images_padded[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        masks_scaled = masks_padded[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        images_orig = F.interpolate(images_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        masks_orig = F.interpolate(masks_scaled, size=(H_orig, W_orig), mode='nearest')
        images_orig_cpu = images_orig.cpu().permute(0, 2, 3, 1)
        masks_orig_cpu = masks_orig.cpu()

        num_views = world_points_orig.shape[0]
        view_pointmaps = np.zeros((num_views, H_orig, W_orig, 3), dtype=np.float32)
        view_masks = np.zeros((num_views, H_orig, W_orig), dtype=bool)
        view_colormaps = np.zeros((num_views, H_orig, W_orig, 3), dtype=np.float32)
        view_confmaps = np.zeros((num_views, H_orig, W_orig), dtype=np.float32)
        foreground_points_list, foreground_colors_list = [], []
        view_names = ['foreground', '0', '1', '2', '3'][:num_views]

        for view_idx in range(num_views):
            points_map = world_points_orig[view_idx].cpu().numpy()
            colors_map = images_orig_cpu[view_idx].numpy()
            conf_map = conf_orig[view_idx].cpu().numpy()
            mask_binary = (masks_orig_cpu[view_idx].squeeze(0).numpy() > 0.5)

            view_pointmaps[view_idx] = points_map
            view_masks[view_idx] = mask_binary
            view_colormaps[view_idx] = colors_map
            view_confmaps[view_idx] = conf_map

            foreground_points_list.append(points_map[mask_binary])
            foreground_colors_list.append(colors_map[mask_binary])

        all_fg_points = np.concatenate(foreground_points_list) if foreground_points_list else np.zeros((0, 3))
        all_fg_colors = np.concatenate(foreground_colors_list) if foreground_colors_list else np.zeros((0, 3))

        complete_points = None
        complete_colors = None
        if isinstance(recon.raw, dict) and 'complete_points' in recon.raw:
            cp = np.asarray(recon.raw['complete_points'], dtype=np.float32)
            if cp.ndim == 2 and cp.shape[0] > 0:
                complete_points = cp
                if 'complete_colors' in recon.raw:
                    complete_colors = np.asarray(recon.raw['complete_colors'], dtype=np.float32)
                else:
                    complete_colors = np.full((len(complete_points), 3), 0.7, dtype=np.float32)
                # Prefer full completed geometry for the PLY export.
                all_fg_points = complete_points
                all_fg_colors = complete_colors

        intrinsics_final_list = resized.intrinsics.cpu().numpy()
        extrinsics_final_list = resized.extrinsics.cpu().numpy()
        
        # Save results
        pointcloud_dir = Path(output_dir) / frame_id / 'pointcloud'
        ensure_dir(pointcloud_dir)
        
        if len(all_fg_points) > 0:
            fg_pcd = o3d.geometry.PointCloud()
            fg_pcd.points = o3d.utility.Vector3dVector(all_fg_points)
            fg_pcd.colors = o3d.utility.Vector3dVector(all_fg_colors)
            o3d.io.write_point_cloud(str(pointcloud_dir / f"{frame_id}_foreground_5_views.ply"), fg_pcd)
        
        mapping_path = pointcloud_dir / f"{frame_id}_foreground_5_views.npz"
        save_kwargs = dict(
                foreground_pointmaps=view_pointmaps,
                foreground_masks=view_masks,
                colors=view_colormaps,
                confidences=view_confmaps,
                image_names=view_names,
                original_size=[H_orig, W_orig],
                intrinsics=np.array(intrinsics_final_list),
                extrinsics=np.array(extrinsics_final_list),
                reconstruction_backend=self.backend.name,
                pointmaps_source=resized.pointmaps_source)
        if complete_points is not None:
            save_kwargs['complete_points'] = complete_points
            save_kwargs['complete_colors'] = complete_colors
        np.savez(str(mapping_path), **save_kwargs)
        
        return {
            'frame_id': frame_id,
            'num_points': len(all_fg_points),
            'output_dir': str(pointcloud_dir)
        }
    
    def batch_process(self, 
                     folder: str,
                     num_frames: Optional[int] = None):
        """Batch process all frames.
        
        Args:
            folder: Data directory.
            num_frames: Number of frames to process (None for all).
        
        Returns:
            List of result dicts.
        """
        frame_ids = find_frame_dirs(folder, max_frames=num_frames)
        
        if len(frame_ids) == 0:
            raise ValueError(f"No frame directories found: {folder}")
        
        if self.backend is None:
            self.load_model()
        
        view_order = ['foreground', '0', '1', '2', '3']
        
        results = []
        failed_frames = []
        
        for frame_id in tqdm(frame_ids, desc="Foreground", unit="frame"):
            try:
                image_dir = Path(folder) / frame_id / "images"
                mask_dir = Path(folder) / frame_id / "masks"
                if self.backend is not None and self.backend.name == 'pixal3d':
                    image_paths, mask_paths = self._pixal3d_single_view_paths(
                        frame_id, image_dir, mask_dir
                    )
                else:
                    image_paths = [str(image_dir / f"{frame_id}_{v}.png") for v in view_order]
                    mask_paths = [str(mask_dir / f"{frame_id}_{v}_mask.png") for v in view_order]
                
                result = self.process_frame(frame_id, image_paths, mask_paths, folder)
                results.append(result)
                
            except Exception as e:
                failed_frames.append((frame_id, str(e)))
        
        print(f"\nForeground done: {len(results)}/{len(frame_ids)} frames succeeded.")
        if failed_frames:
            print(f"  Failed: {len(failed_frames)}")
            for frame_id, error in failed_frames[:5]:
                print(f"    {frame_id}: {error}")
            if len(failed_frames) > 5:
                print(f"    ... and {len(failed_frames) - 5} more")

        if len(results) == 0:
            raise RuntimeError(
                f'Foreground point-cloud generation failed for all {len(frame_ids)} frames.'
            )
        
        return results

    @staticmethod
    def _pixal3d_single_view_paths(
        frame_id: str,
        image_dir: Path,
        mask_dir: Path,
    ) -> Tuple[List[str], List[str]]:
        """Resolve single-view original/mask inputs for Pixal3D (no SV4D views)."""
        original = image_dir / f'{frame_id}_original.png'
        foreground = image_dir / f'{frame_id}_foreground.png'
        mask_fg = mask_dir / f'{frame_id}_foreground_mask.png'
        mask_orig = mask_dir / f'{frame_id}_original_mask.png'

        if original.is_file():
            image_path = original
            if mask_fg.is_file():
                mask_path = mask_fg
            elif mask_orig.is_file():
                mask_path = mask_orig
            else:
                raise FileNotFoundError(
                    f'Pixal3D: no FG mask for {frame_id} '
                    f'(tried {mask_fg.name}, {mask_orig.name})'
                )
        elif foreground.is_file():
            image_path = foreground
            if mask_fg.is_file():
                mask_path = mask_fg
            elif mask_orig.is_file():
                mask_path = mask_orig
            else:
                raise FileNotFoundError(
                    f'Pixal3D: no FG mask for {frame_id} with {foreground.name}'
                )
        else:
            raise FileNotFoundError(
                f'Pixal3D: missing {original.name} and {foreground.name} in {image_dir}'
            )
        return [str(image_path)], [str(mask_path)]
    
    @classmethod
    def from_config(cls, config):
        """Create generator from config."""
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        
        target_long_edge, divisor = reconstruction_preprocess_params_from_config(config)

        return cls(
            device=config.get('common.device', 'cuda'),
            target_long_edge=target_long_edge,
            divisor=divisor,
            reconstruction_backend=create_reconstruction_backend(config),
        )


class BackgroundPointCloudGenerator:
    """Background point cloud generator using a monocular lifting backend."""

    def __init__(self,
                 device: str = 'cuda',
                 confidence_threshold: float = 50.0,
                 fg_depth_filter: bool = True,
                 fg_depth_mad_k: float = 2.5,
                 pad_pixels: int = 5,
                 voxel_size: float = 0.001,
                 outlier_nb_neighbors: int = 500,
                 outlier_std_ratio: float = 1.5,
                 point_source: str = 'backproject',
                 monocular_image: str = 'original',
                 target_long_edge: int = 518,
                 divisor: int = 14,
                 fg_bg_split_config: Optional[FgBgSplitConfig] = None,
                 lifting_backend: Optional[ReconstructionBackend] = None,
                 lift_mode: str = 'dpg_split',
                 omega_official_config: Optional[OmegaOfficialFilterConfig] = None):
        """
        Args:
            device: Compute device.
            confidence_threshold: BG confidence percentile (%); drops lowest X% of aggregated BG points.
            fg_depth_filter: If True, drop near/far MAD depth outliers from per-frame FG partials.
            fg_depth_mad_k: MAD multiplier for FG depth cull band (default 2.5).
            pad_pixels: Mask dilation in pixels.
            voxel_size: Voxel downsampling size.
            outlier_nb_neighbors: Number of neighbors for outlier detection.
            outlier_std_ratio: Std deviation ratio for outlier detection.
            point_source: Point source ('point_map' or 'backproject').
            monocular_image: Monocular image stem ('original' or 'foreground').
            target_long_edge: Preprocess long edge for logging.
            divisor: Preprocess patch divisor for logging.
            lifting_backend: Monocular lifting backend (page4d_dpg or vggt_omega).
            lift_mode: 'dpg_split' (legacy FG/BG) or 'official_scene' (dense Omega scene).
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.fg_depth_filter = bool(fg_depth_filter)
        self.fg_depth_mad_k = float(fg_depth_mad_k)
        self.pad_pixels = pad_pixels
        self.voxel_size = voxel_size
        self.outlier_nb_neighbors = outlier_nb_neighbors
        self.outlier_std_ratio = outlier_std_ratio
        self.point_source = point_source
        self.target_long_edge = target_long_edge
        self.divisor = divisor
        if monocular_image not in ('original', 'foreground'):
            raise ValueError(
                f"monocular_image must be 'original' or 'foreground', got {monocular_image!r}"
            )
        self.monocular_image = monocular_image
        self.fg_bg_split_config = fg_bg_split_config or FgBgSplitConfig()
        self.lift_mode = lift_mode
        self.omega_official_config = omega_official_config or OmegaOfficialFilterConfig()
        self.backend = lifting_backend
        self.model = None

    def load_model(self):
        """Load monocular lifting backend."""
        if self.backend is None:
            raise RuntimeError('Backend not configured; use from_config() or pass lifting_backend')
        self.backend.load()
        self.model = getattr(self.backend, 'model', None)
        return self.backend

    def process_batch(self,
                     image_paths: List[str],
                     mask_paths: List[str],
                     frame_ids: List[str]) -> Tuple[Dict, List[Dict]]:
        """Batch inference: generate global background + per-frame foreground."""
        if self.backend is None:
            self.load_model()

        preprocess = self.backend.preprocess(image_paths, mask_paths)
        recon = self.backend.infer(preprocess)
        resized = resize_reconstruction_to_original(recon, preprocess)

        H_orig, W_orig = resized.original_size
        pad_top, _, pad_left, _ = preprocess.pad_coords[0].tolist()
        H_scaled, W_scaled = preprocess.scaled_sizes[0].tolist()
        num_frames = resized.pointmaps.shape[0]

        if self.point_source == 'point_map' and resized.pointmaps_source == 'native':
            world_points_orig = resized.pointmaps
            conf_orig = resized.point_confidences
        elif self.point_source == 'backproject' or resized.pointmaps_source == 'backproject':
            intrinsic_orig = resized.intrinsics
            world_points_orig = backproject_depth_to_points_batch(
                resized.depths, intrinsic_orig, resized.extrinsics
            )
            world_points_orig = world_points_orig.reshape(num_frames, H_orig, W_orig, 3)
            conf_orig = resized.depth_confidences
        elif self.point_source == 'point_map':
            world_points_orig = resized.pointmaps
            conf_orig = resized.point_confidences
        else:
            raise ValueError(f"Unknown point_source: {self.point_source}")

        images_padded = preprocess.images_padded
        masks_padded = preprocess.masks_padded
        images_scaled = images_padded[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        masks_scaled = masks_padded[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]

        images_orig = F.interpolate(images_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        masks_orig = F.interpolate(masks_scaled, size=(H_orig, W_orig), mode='nearest')

        images_orig_cpu = images_orig.cpu().permute(0, 2, 3, 1)
        masks_orig_cpu = masks_orig.cpu()

        if self.lift_mode == 'official_scene':
            return self._process_batch_official_scene(
                resized=resized,
                world_points_orig=world_points_orig,
                conf_orig=conf_orig,
                images_orig_cpu=images_orig_cpu,
                masks_orig_cpu=masks_orig_cpu,
                frame_ids=frame_ids,
                num_frames=num_frames,
            )

        background_points_all = []
        background_colors_all = []
        background_confs_all = []
        camera_data = {}
        foreground_frames = []

        for frame_idx in tqdm(range(num_frames), desc="Background", unit="frame"):
            frame_id = frame_ids[frame_idx]

            intrinsic_np = resized.intrinsics[frame_idx].cpu().numpy()
            extrinsic_np = resized.extrinsics[frame_idx].cpu().numpy()

            camera_data[frame_id] = {
                'extrinsic': extrinsic_np.tolist(),
                'intrinsic': intrinsic_np.tolist(),
            }

            points_map = world_points_orig[frame_idx].cpu().numpy()
            colors_map = images_orig_cpu[frame_idx].numpy()
            conf_map = conf_orig[frame_idx].cpu().numpy()
            if conf_map.ndim > 2:
                conf_map = conf_map.squeeze(-1)
            fg_mask_binary = (masks_orig_cpu[frame_idx].squeeze(0).numpy() > 0.5)

            split = split_fg_bg(
                mask_fg=fg_mask_binary,
                points_map=points_map,
                extrinsic_3x4=extrinsic_np,
                pad_pixels=self.pad_pixels,
                conf_map=conf_map,
                config=self.fg_bg_split_config,
            )
            fg_mask_2d = split['fg_mask']
            bg_mask_2d = split['bg_mask']
            padded_mask = split['padded_mask']
            fused_foreground_mask = split['fused_foreground_mask']

            fg_points = points_map[fg_mask_2d]
            fg_colors = colors_map[fg_mask_2d]
            bg_points = points_map[bg_mask_2d]
            bg_colors = colors_map[bg_mask_2d]
            bg_confs = conf_map[bg_mask_2d]

            background_points_all.append(bg_points)
            background_colors_all.append(bg_colors)
            background_confs_all.append(bg_confs)

            foreground_frames.append({
                'frame_id': frame_id,
                'foreground_pointmap': points_map,
                'foreground_mask': fg_mask_2d,
                'sam_foreground_mask': fg_mask_binary,
                'fused_foreground_mask': fused_foreground_mask,
                'padded_mask': padded_mask,
                'color': colors_map,
                'confidence': conf_map,
                'foreground_points': fg_points,
                'foreground_colors': fg_colors,
                'intrinsic': intrinsic_np,
                'extrinsic': extrinsic_np,
            })

        self._debug_lift_metrics(
            resized=resized,
            world_points_orig=world_points_orig,
            conf_orig=conf_orig,
            num_frames=num_frames,
        )

        return {
            'background_points': background_points_all,
            'background_colors': background_colors_all,
            'background_confs': background_confs_all,
            'camera_data': camera_data,
            'image_size': (H_orig, W_orig),
            'lifting_backend': self.backend.name,
            'pointmaps_source': resized.pointmaps_source,
        }, foreground_frames

    def _process_batch_official_scene(
        self,
        *,
        resized,
        world_points_orig: torch.Tensor,
        conf_orig: torch.Tensor,
        images_orig_cpu: torch.Tensor,
        masks_orig_cpu: torch.Tensor,
        frame_ids: List[str],
        num_frames: int,
    ) -> Tuple[Dict, List[Dict]]:
        """Dense scene lift using official Omega confidence / depth-edge filtering."""
        cfg = self.omega_official_config
        scene_points_all = []
        scene_colors_all = []
        scene_confs_all = []
        camera_data = {}
        foreground_frames = []

        depths_np = resized.depths.detach().cpu().numpy()
        conf_np = conf_orig.detach().cpu().numpy()
        if cfg.filter_depth_edges:
            conf_np = apply_depth_edge_to_confidence(
                depths_np,
                conf_np,
                rtol=cfg.depth_edge_rtol,
            )

        for frame_idx in tqdm(range(num_frames), desc='Official scene', unit='frame'):
            frame_id = frame_ids[frame_idx]
            intrinsic_np = resized.intrinsics[frame_idx].cpu().numpy()
            extrinsic_np = resized.extrinsics[frame_idx].cpu().numpy()
            camera_data[frame_id] = {
                'extrinsic': extrinsic_np.tolist(),
                'intrinsic': intrinsic_np.tolist(),
            }

            points_map = world_points_orig[frame_idx].cpu().numpy()
            colors_map = images_orig_cpu[frame_idx].numpy()
            conf_map = conf_np[frame_idx]
            if conf_map.ndim > 2:
                conf_map = conf_map.squeeze(-1)
            fg_mask_binary = (masks_orig_cpu[frame_idx].squeeze(0).numpy() > 0.5)

            flat_pts = points_map.reshape(-1, 3)
            flat_conf = conf_map.reshape(-1)
            valid = np.isfinite(flat_pts).all(axis=1) & (flat_conf > 0)
            valid = valid.reshape(conf_map.shape)

            scene_pts = points_map[valid]
            scene_cols = colors_map[valid]
            scene_conf = conf_map[valid]
            scene_points_all.append(scene_pts)
            scene_colors_all.append(scene_cols)
            scene_confs_all.append(scene_conf)

            empty_fg_mask = np.zeros(conf_map.shape, dtype=bool)
            foreground_frames.append({
                'frame_id': frame_id,
                'foreground_pointmap': points_map,
                'foreground_mask': empty_fg_mask,
                'sam_foreground_mask': fg_mask_binary,
                'fused_foreground_mask': empty_fg_mask.copy(),
                'padded_mask': empty_fg_mask.copy(),
                'color': colors_map,
                'confidence': conf_map,
                'foreground_points': np.zeros((0, 3), dtype=np.float32),
                'foreground_colors': np.zeros((0, 3), dtype=np.float32),
                'intrinsic': intrinsic_np,
                'extrinsic': extrinsic_np,
            })

        self._debug_lift_metrics(
            resized=resized,
            world_points_orig=world_points_orig,
            conf_orig=torch.from_numpy(conf_np),
            num_frames=num_frames,
        )

        h_orig, w_orig = resized.original_size
        return {
            'background_points': scene_points_all,
            'background_colors': scene_colors_all,
            'background_confs': scene_confs_all,
            'camera_data': camera_data,
            'image_size': (h_orig, w_orig),
            'lifting_backend': self.backend.name,
            'pointmaps_source': resized.pointmaps_source,
            'lift_mode': 'official_scene',
        }, foreground_frames

    def _debug_lift_metrics(
        self,
        *,
        resized,
        world_points_orig: torch.Tensor,
        conf_orig: torch.Tensor,
        num_frames: int,
    ) -> None:
        """Emit diagnostic metrics for lift quality analysis (debug session)."""
        # #region agent log
        import json
        import os
        import time
        log_path = os.environ.get(
            'FREEORBIT_DEBUG_LOG',
            '/projects/bbug/ht28/FreeOrbit4D/.cursor/debug-a4ce5d.log',
        )
        try:
            h, w = resized.original_size
            u, v = w // 2, int(h * 0.75)
            pts = []
            for fi in range(min(num_frames, 10)):
                if fi < world_points_orig.shape[0]:
                    pts.append(world_points_orig[fi, v, u].detach().cpu().numpy().tolist())
            conf_slice = conf_orig[: min(num_frames, 10), v, u].detach().cpu().numpy()
            depth_med = float(resized.depths.median().detach().cpu())
            conf_bg = conf_orig.reshape(num_frames, -1)
            payload = {
                'sessionId': 'a4ce5d',
                'runId': os.environ.get('FREEORBIT_DEBUG_RUN', 'lift'),
                'hypothesisId': 'H3',
                'location': 'pointcloud.py:_debug_lift_metrics',
                'message': 'monocular_lift_batch_stats',
                'data': {
                    'backend': self.backend.name if self.backend else 'unknown',
                    'num_frames': num_frames,
                    'depth_median': depth_med,
                    'conf_min': float(conf_orig.min().detach().cpu()),
                    'conf_median': float(conf_orig.median().detach().cpu()),
                    'static_pixel_uv': [u, v],
                    'static_pixel_pts_first10': pts,
                    'static_pixel_conf_first10': conf_slice.tolist(),
                },
                'timestamp': int(time.time() * 1000),
            }
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(payload) + '\n')
        except OSError:
            pass
        # #endregion

    def _points_to_pcd(self, points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(
            np.clip(colors, 0, 1) if colors.max() > 1.0 else colors
        )
        return pcd

    def _filter_foreground_frame(self, fg_frame: Dict) -> Dict:
        """Drop near/far MAD depth outliers from per-frame FG partials."""
        if not self.fg_depth_filter:
            return fg_frame

        points_map = fg_frame['foreground_pointmap']
        colors_map = fg_frame['color']
        fg_mask = np.asarray(fg_frame['foreground_mask'], dtype=bool)
        extrinsic = np.asarray(fg_frame['extrinsic'], dtype=np.float64)

        z_cam = world_points_to_camera_z(points_map, extrinsic)
        filtered_mask, z_median, z_near, z_far = _fg_depth_mad_keep_mask(
            z_cam, fg_mask, self.fg_depth_mad_k
        )

        n_before = int(fg_mask.sum())
        n_after = int(filtered_mask.sum())

        fg_frame = dict(fg_frame)
        fg_frame['foreground_mask'] = filtered_mask
        fg_frame['foreground_points'] = points_map[filtered_mask]
        fg_frame['foreground_colors'] = colors_map[filtered_mask]
        if n_before > 0 and n_after < n_before:
            print(
                f"  FG depth filter ({fg_frame['frame_id']}): "
                f"{n_before:,} -> {n_after:,} points "
                f"(median_z={z_median:.4f}, "
                f"z in [{z_near:.4f}, {z_far:.4f}], mad_k={self.fg_depth_mad_k})"
            )
        return fg_frame

    def _filter_background_pcd(
        self,
        global_bg_points: np.ndarray,
        global_bg_colors: np.ndarray,
        global_bg_confs: np.ndarray,
    ) -> Optional[o3d.geometry.PointCloud]:
        conf_mask = _confidence_pass_mask(
            global_bg_confs,
            np.ones(global_bg_confs.shape, dtype=bool),
            self.confidence_threshold,
        )
        bg_points_conf = global_bg_points[conf_mask]
        bg_colors_conf = global_bg_colors[conf_mask]

        if len(bg_points_conf) == 0:
            print('Warning: no points remain after confidence filtering, skipping save.')
            return None

        bg_pcd = self._points_to_pcd(bg_points_conf, bg_colors_conf)

        if self.voxel_size:
            bg_pcd = bg_pcd.voxel_down_sample(voxel_size=self.voxel_size)

        nb_neighbors = min(self.outlier_nb_neighbors, len(bg_pcd.points))
        if nb_neighbors > 1:
            bg_pcd, _ = bg_pcd.remove_statistical_outlier(
                nb_neighbors=nb_neighbors, std_ratio=self.outlier_std_ratio
            )
        return bg_pcd
    
    def generate_global_background(self, data_dir: str, num_frames: Optional[int] = None):
        """Generate global background point cloud."""
        frame_ids = find_frame_dirs(data_dir, max_frames=num_frames)
        
        if len(frame_ids) == 0:
            raise ValueError(f"No frames found: {data_dir}")

        print(
            f"Monocular lift ({self.backend.name if self.backend else 'unknown'}, "
            f"mode={self.lift_mode}): "
            f"target_long_edge={self.target_long_edge}, "
            f"divisor={self.divisor}, monocular_image={self.monocular_image}"
        )
        
        image_paths = []
        mask_paths = []
        
        for frame_id in frame_ids:
            image_path = (
                Path(data_dir) / frame_id / "images" / f"{frame_id}_{self.monocular_image}.png"
            )
            mask_path = Path(data_dir) / frame_id / "masks" / f"{frame_id}_foreground_mask.png"
            
            if image_path.exists() and mask_path.exists():
                image_paths.append(str(image_path))
                mask_paths.append(str(mask_path))
        
        if self.backend is None:
            self.load_model()

        bg_data, fg_frames = self.process_batch(image_paths, mask_paths, frame_ids)
        
        # Save foreground point clouds and mappings
        for fg_frame in fg_frames:
            if bg_data.get('lift_mode') != 'official_scene':
                fg_frame = self._filter_foreground_frame(fg_frame)
            frame_id = fg_frame['frame_id']
            pointcloud_dir = Path(data_dir) / frame_id / 'pointcloud'
            ensure_dir(pointcloud_dir)
            
            if len(fg_frame['foreground_points']) > 0:
                fg_pcd = o3d.geometry.PointCloud()
                fg_pcd.points = o3d.utility.Vector3dVector(fg_frame['foreground_points'])
                fg_pcd.colors = o3d.utility.Vector3dVector(fg_frame['foreground_colors'])
                o3d.io.write_point_cloud(str(pointcloud_dir / f"{frame_id}_foreground_1_view.ply"), fg_pcd)
            
            mapping_path = pointcloud_dir / f"{frame_id}_foreground_1_view.npz"
            save_kwargs = dict(
                foreground_pointmap=fg_frame['foreground_pointmap'],
                foreground_mask=fg_frame['foreground_mask'],
                padded_mask=fg_frame['padded_mask'],
                color=fg_frame['color'],
                confidence=fg_frame['confidence'],
                pad_pixels=self.pad_pixels,
                original_size=bg_data['image_size'],
                intrinsic=fg_frame['intrinsic'],
                extrinsic=fg_frame['extrinsic'],
                lifting_backend=bg_data['lifting_backend'],
                coordinate_space='scene_global',
                pointmaps_source=bg_data['pointmaps_source'],
                lift_mode=bg_data.get('lift_mode', 'dpg_split'),
            )
            if 'sam_foreground_mask' in fg_frame:
                save_kwargs['sam_foreground_mask'] = fg_frame['sam_foreground_mask']
            if 'fused_foreground_mask' in fg_frame:
                save_kwargs['fused_foreground_mask'] = fg_frame['fused_foreground_mask']
            np.savez(str(mapping_path), **save_kwargs)
        
        # Process global background / scene point cloud
        global_bg_points = np.concatenate(bg_data['background_points'])
        global_bg_colors = np.concatenate(bg_data['background_colors'])
        global_bg_confs = np.concatenate(bg_data['background_confs'])

        if len(global_bg_points) > 0:
            if bg_data.get('lift_mode') == 'official_scene':
                global_bg_points, global_bg_colors, global_bg_confs = filter_scene_arrays(
                    global_bg_points,
                    global_bg_colors,
                    global_bg_confs,
                    self.omega_official_config,
                )
                if len(global_bg_points) == 0:
                    print('Warning: no points remain after official scene filtering.')
                    return bg_data
                bg_pcd_final = self._points_to_pcd(global_bg_points, global_bg_colors)
            else:
                bg_pcd_final = self._filter_background_pcd(
                    global_bg_points, global_bg_colors, global_bg_confs
                )
                if bg_pcd_final is None:
                    return bg_data

            bg_ply_path = Path(data_dir) / 'global_background.ply'
            o3d.io.write_point_cloud(str(bg_ply_path), bg_pcd_final)
            print(
                f'Background saved: {bg_ply_path} '
                f'({len(global_bg_points):,} -> {len(bg_pcd_final.points):,} points)'
            )
            if bg_data.get('lift_mode') == 'official_scene':
                scene_ply_path = Path(data_dir) / 'global_scene.ply'
                o3d.io.write_point_cloud(str(scene_ply_path), bg_pcd_final)
                print(f'Scene cloud saved: {scene_ply_path}')
        else:
            print('Warning: background point cloud is empty.')
        
        # Save camera parameters
        camera_json_data = {
            'image_size': list(bg_data['image_size']),
            'coordinate_system': 'y-down (original)',
            'lifting_backend': bg_data['lifting_backend'],
            'coordinate_space': 'scene_global',
            'lift_mode': bg_data.get('lift_mode', 'dpg_split'),
        }
        camera_json_data.update(bg_data['camera_data'])
        
        camera_json_path = Path(data_dir) / "global_camera.json"
        with open(camera_json_path, "w") as f:
            json.dump(camera_json_data, f, indent=4)
        print(f"Camera params saved: {camera_json_path} ({len(bg_data['camera_data'])} frames)")
        
        return bg_data
    
    @classmethod
    def from_config(cls, config):
        """Create generator from config."""
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        
        target_long_edge, divisor = reconstruction_preprocess_params_from_config(
            config, for_background=True
        )

        split_cfg = FgBgSplitConfig(
            mode=config.get('stage_1.background.fg_bg_split_mode', 'mask_only'),
            exclude_border=bool(config.get('stage_1.background.fusion_exclude_border', True)),
        )

        omega_cfg = config.get('stage_1.background.vggt_omega', {}) or {}
        lift_mode = config.get('stage_1.background.lift_mode', 'dpg_split')
        if config.get('stage_1.background.lifting_backend') == 'vggt_omega':
            lift_mode = config.get(
                'stage_1.background.vggt_omega.lift_mode',
                lift_mode,
            )

        omega_official = OmegaOfficialFilterConfig(
            conf_percentile=float(
                omega_cfg.get(
                    'conf_percentile',
                    config.get('stage_1.background.confidence_threshold', 20.0),
                )
            ),
            filter_depth_edges=bool(omega_cfg.get('filter_depth_edges', True)),
            depth_edge_rtol=float(omega_cfg.get('depth_edge_rtol', 0.03)),
            mask_sky=bool(omega_cfg.get('mask_sky', False)),
            mask_black_bg=bool(omega_cfg.get('mask_black_bg', False)),
            mask_white_bg=bool(omega_cfg.get('mask_white_bg', False)),
            max_scene_points=int(omega_cfg.get('max_scene_points', 0)),
        )

        conf_threshold = (
            omega_official.conf_percentile
            if lift_mode == 'official_scene'
            else config.get('stage_1.background.confidence_threshold', 50.0)
        )

        return cls(
            device=config.get('common.device', 'cuda'),
            confidence_threshold=conf_threshold,
            fg_depth_filter=bool(
                config.get('stage_1.background.fg_depth_filter', True)
            ),
            fg_depth_mad_k=float(
                config.get('stage_1.background.fg_depth_mad_k', 2.5)
            ),
            pad_pixels=config.get('stage_1.background.pad_pixels', 5),
            voxel_size=config.get('stage_1.background.voxel_size', 0.001),
            outlier_nb_neighbors=config.get('stage_1.background.outlier_nb_neighbors', 500),
            outlier_std_ratio=config.get('stage_1.background.outlier_std_ratio', 1.5),
            point_source=config.get('stage_1.background.point_source', 'backproject'),
            monocular_image=config.get('stage_1.background.monocular_image', 'original'),
            target_long_edge=target_long_edge,
            divisor=divisor,
            fg_bg_split_config=split_cfg,
            lift_mode=lift_mode,
            omega_official_config=omega_official,
            lifting_backend=create_monocular_lifting_backend(config),
        )


if __name__ == '__main__':
    from utils.config import Config
    
    config = Config()
    
    fg_gen = ForegroundPointCloudGenerator.from_config(config)
    print(f"Foreground generator created: device={fg_gen.device}, long_edge={fg_gen.target_long_edge}")
    
    bg_gen = BackgroundPointCloudGenerator.from_config(config)
    print(
        f"Background generator created: device={bg_gen.device}, "
        f"long_edge={bg_gen.target_long_edge}, divisor={bg_gen.divisor}, "
        f"source={bg_gen.point_source}"
    )
