"""Tests for monocular lifting backend integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np
import torch

from core.fg_bg_split import FgBgSplitConfig
from core.pointcloud import (
    BackgroundPointCloudGenerator,
    _confidence_pass_mask,
    _confidence_percentile_threshold,
    _fg_depth_mad_keep_mask,
    reconstruction_preprocess_params_from_config,
)
from core.reconstruction.monocular_factory import create_monocular_lifting_backend, list_monocular_lifting_backends
from core.reconstruction.schema import PreprocessInfo, ReconstructionOutput
from utils.config import Config


class _MockMonocularBackend:
    name = 'mock_lifting'

    def __init__(self):
        self.model = object()
        self.loaded = False
        self.unloaded = False

    def load(self):
        self.loaded = True

    def unload(self):
        self.model = None
        self.unloaded = True

    def preprocess(self, image_paths: List[str], mask_paths: List[str]) -> PreprocessInfo:
        n = len(image_paths)
        h_pad, w_pad = 32, 48
        h_orig, w_orig = 64, 96
        return PreprocessInfo(
            padded_sizes=torch.tensor([[h_pad, w_pad]] * n),
            scaled_sizes=torch.tensor([[h_pad, w_pad]] * n),
            original_sizes=torch.tensor([[h_orig, w_orig]] * n),
            pad_coords=torch.zeros((n, 4), dtype=torch.int32),
            images_padded=torch.rand(n, 3, h_pad, w_pad),
            masks_padded=torch.zeros(n, 1, h_pad, w_pad),
        )

    def infer(self, preprocess: PreprocessInfo) -> ReconstructionOutput:
        n = preprocess.images_padded.shape[0]
        h, w = 32, 48
        extrinsics = torch.zeros(1, n, 3, 4)
        extrinsics[..., 0, 0] = 1.0
        extrinsics[..., 1, 1] = 1.0
        extrinsics[..., 2, 2] = 1.0
        intrinsics = torch.tensor(
            [[[500.0, 0.0, w / 2], [0.0, 500.0, h / 2], [0.0, 0.0, 1.0]]]
        ).expand(1, n, -1, -1).clone()
        depths = torch.ones(1, n, h, w) * 2.0
        depth_conf = torch.ones(1, n, h, w) * 5.0
        return ReconstructionOutput(
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            depths=depths,
            depth_confidences=depth_conf,
            pointmaps=None,
            point_confidences=None,
            backend_name=self.name,
            pointmaps_source='backproject',
        )


class TestMonocularLiftingFactory(unittest.TestCase):
    def test_list_backends(self):
        names = list_monocular_lifting_backends()
        self.assertIn('page4d_dpg', names)
        self.assertIn('vggt_omega', names)

    def test_create_page4d_from_config(self):
        config = Config()
        backend = create_monocular_lifting_backend(config)
        self.assertEqual(backend.name, 'page4d_dpg')

    def test_create_omega_from_config(self):
        config = Config()
        config.update('stage_1.background.lifting_backend', 'vggt_omega')
        backend = create_monocular_lifting_backend(config)
        self.assertEqual(backend.name, 'vggt_omega')
        self.assertEqual(backend.preprocess_mode, 'balanced')

    def test_from_config_official_scene_lift_mode(self):
        config = Config()
        config.update('stage_1.background.lifting_backend', 'vggt_omega')
        config.update('stage_1.background.vggt_omega.lift_mode', 'official_scene')
        gen = BackgroundPointCloudGenerator.from_config(config)
        self.assertEqual(gen.lift_mode, 'official_scene')
        self.assertEqual(gen.omega_official_config.conf_percentile, 20.0)

    def test_omega_lifting_preprocess_params(self):
        config = Config()
        config.update('stage_1.background.lifting_backend', 'vggt_omega')
        edge, div = reconstruction_preprocess_params_from_config(config, for_background=True)
        self.assertEqual((edge, div), (512, 16))

    def test_page4d_lifting_preprocess_params(self):
        config = Config()
        edge, div = reconstruction_preprocess_params_from_config(config, for_background=True)
        self.assertEqual((edge, div), (518, 14))

    def test_fg_omega_bg_page4d_independent(self):
        config = Config()
        config.update('stage_1.foreground.reconstruction_backend', 'vggt_omega')
        edge, div = reconstruction_preprocess_params_from_config(config, for_background=True)
        self.assertEqual((edge, div), (512, 14))

    def test_from_config_fg_depth_filter(self):
        config = Config()
        config.update('stage_1.background.fg_depth_filter', True)
        config.update('stage_1.background.fg_depth_mad_k', 3.0)
        gen = BackgroundPointCloudGenerator.from_config(config)
        self.assertTrue(gen.fg_depth_filter)
        self.assertEqual(gen.fg_depth_mad_k, 3.0)


class TestConfidenceFiltering(unittest.TestCase):
    def test_percentile_threshold_zero_disables(self):
        confs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(_confidence_percentile_threshold(confs, 0.0), 0.0)

    def test_percentile_threshold_drops_lowest(self):
        confs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(_confidence_percentile_threshold(confs, 50.0), 3.0)

    def test_confidence_pass_mask_per_frame(self):
        conf_map = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ])
        fg_mask = np.array([
            [True, True, False],
            [True, True, True],
        ])
        filtered = _confidence_pass_mask(conf_map, fg_mask, 50.0)
        self.assertEqual(int(filtered.sum()), 2)
        self.assertTrue(filtered[1, 0])
        self.assertTrue(filtered[1, 1])


class TestFgDepthMadFiltering(unittest.TestCase):
    def test_fg_depth_mad_drops_near_and_far_outliers(self):
        # Tight FG cluster around ~2.0 plus one near and one far spike
        z_cam = np.array([
            [2.0, 2.05, 0.05],
            [1.95, 2.0, 10.0],
        ], dtype=np.float64)
        fg_mask = np.array([
            [True, True, True],
            [True, True, True],
        ], dtype=bool)
        keep, z_median, z_near, z_far = _fg_depth_mad_keep_mask(
            z_cam, fg_mask, mad_k=2.5
        )
        self.assertAlmostEqual(z_median, 2.0, places=5)
        self.assertFalse(keep[0, 2])  # near outlier removed
        self.assertFalse(keep[1, 2])  # far outlier removed
        self.assertEqual(int(keep.sum()), 4)
        self.assertLess(z_near, z_median)
        self.assertGreater(z_far, z_median)

    def test_filter_foreground_frame_drops_near_and_far_points(self):
        gen = BackgroundPointCloudGenerator(
            device='cpu',
            fg_depth_filter=True,
            fg_depth_mad_k=2.5,
        )
        # World points with identity extrinsic => camera Z = world Z
        points = np.zeros((2, 3, 3), dtype=np.float32)
        depths = np.array([
            [2.0, 2.05, 0.05],
            [1.95, 2.0, 10.0],
        ], dtype=np.float32)
        points[..., 2] = depths
        fg_frame = {
            'frame_id': '00000',
            'foreground_pointmap': points,
            'color': np.ones((2, 3, 3), dtype=np.float32),
            'confidence': np.ones((2, 3), dtype=np.float32),
            'foreground_mask': np.array([
                [True, True, True],
                [True, True, True],
            ], dtype=bool),
            'extrinsic': np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
            ], dtype=np.float64),
        }
        filtered = gen._filter_foreground_frame(fg_frame)
        self.assertEqual(int(filtered['foreground_mask'].sum()), 4)
        self.assertEqual(len(filtered['foreground_points']), 4)
        self.assertFalse(filtered['foreground_mask'][0, 2])
        self.assertFalse(filtered['foreground_mask'][1, 2])

    def test_filter_foreground_frame_can_disable(self):
        gen = BackgroundPointCloudGenerator(device='cpu', fg_depth_filter=False)
        points = np.zeros((1, 2, 3), dtype=np.float32)
        points[0, 0, 2] = 2.0
        points[0, 1, 2] = 20.0
        fg_frame = {
            'frame_id': '00000',
            'foreground_pointmap': points,
            'color': np.ones((1, 2, 3), dtype=np.float32),
            'foreground_mask': np.array([[True, True]], dtype=bool),
            'extrinsic': np.eye(3, 4, dtype=np.float64),
        }
        filtered = gen._filter_foreground_frame(fg_frame)
        self.assertEqual(int(filtered['foreground_mask'].sum()), 2)


class TestBackgroundGeneratorWithMockBackend(unittest.TestCase):
    def test_process_batch_shapes(self):
        backend = _MockMonocularBackend()
        gen = BackgroundPointCloudGenerator(
            device='cpu',
            point_source='backproject',
            fg_bg_split_config=FgBgSplitConfig(mode='mask_only'),
            lifting_backend=backend,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            frame_ids = ['00000', '00001']
            image_paths = []
            mask_paths = []
            for fid in frame_ids:
                frame_dir = Path(tmpdir) / fid
                (frame_dir / 'images').mkdir(parents=True)
                (frame_dir / 'masks').mkdir(parents=True)
                img = frame_dir / 'images' / f'{fid}_original.png'
                msk = frame_dir / 'masks' / f'{fid}_foreground_mask.png'
                import cv2
                cv2.imwrite(str(img), np.zeros((64, 96, 3), dtype=np.uint8))
                cv2.imwrite(str(msk), np.zeros((64, 96), dtype=np.uint8))
                image_paths.append(str(img))
                mask_paths.append(str(msk))

            bg_data, fg_frames = gen.process_batch(image_paths, mask_paths, frame_ids)

        self.assertEqual(bg_data['lifting_backend'], 'mock_lifting')
        self.assertEqual(bg_data['image_size'], (64, 96))
        self.assertEqual(len(fg_frames), 2)
        for fg in fg_frames:
            self.assertEqual(fg['foreground_pointmap'].shape, (64, 96, 3))
            self.assertEqual(fg['intrinsic'].shape, (3, 3))
            self.assertEqual(fg['extrinsic'].shape, (3, 4))

    def test_npz_metadata_on_save(self):
        backend = _MockMonocularBackend()
        gen = BackgroundPointCloudGenerator(
            device='cpu',
            confidence_threshold=0.0,
            voxel_size=None,
            point_source='backproject',
            fg_bg_split_config=FgBgSplitConfig(mode='fusion'),
            lifting_backend=backend,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            frame_ids = ['00000']
            image_paths = []
            mask_paths = []
            frame_dir = Path(tmpdir) / '00000'
            (frame_dir / 'images').mkdir(parents=True)
            (frame_dir / 'masks').mkdir(parents=True)
            img = frame_dir / 'images' / '00000_original.png'
            msk = frame_dir / 'masks' / '00000_foreground_mask.png'
            import cv2
            cv2.imwrite(str(img), np.zeros((64, 96, 3), dtype=np.uint8))
            mask = np.zeros((64, 96), dtype=np.uint8)
            mask[10:50, 10:80] = 255
            cv2.imwrite(str(msk), mask)
            image_paths.append(str(img))
            mask_paths.append(str(msk))

            gen.generate_global_background(data_dir=tmpdir, num_frames=1)

            npz_path = frame_dir / 'pointcloud' / '00000_foreground_1_view.npz'
            self.assertTrue(npz_path.exists())
            data = np.load(str(npz_path), allow_pickle=True)
            self.assertEqual(str(data['lifting_backend']), 'mock_lifting')
            self.assertEqual(str(data['coordinate_space']), 'scene_global')
            self.assertEqual(str(data['pointmaps_source']), 'backproject')

            cam_path = Path(tmpdir) / 'global_camera.json'
            self.assertTrue(cam_path.exists())
            import json
            cam = json.loads(cam_path.read_text())
            self.assertEqual(cam['lifting_backend'], 'mock_lifting')
            self.assertEqual(cam['coordinate_space'], 'scene_global')


if __name__ == '__main__':
    unittest.main()
