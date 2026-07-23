"""Unit tests for mesh-silhouette FG / point-splat BG compositing."""

from __future__ import annotations

import unittest

import numpy as np

from core.rendering import composite_mesh_fg_bg, composite_mesh_partial_fg_bg


class TestCompositeMeshFgBg(unittest.TestCase):
    def test_floor_pixels_use_bg_even_when_depths_match(self):
        """Floor at same Z as feet must stay BG when not covered by mesh mask."""
        h, w = 4, 4
        fg_depth = np.full((h, w), 2.0, dtype=np.float32)
        bg_depth = np.full((h, w), 2.0, dtype=np.float32)
        fg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        fg_rgb[..., 0] = 255
        bg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        bg_rgb[..., 2] = 255

        fg_mesh_mask = np.zeros((h, w), dtype=bool)
        fg_mesh_mask[1:3, 1:3] = True  # body only, not floor row

        bg_hit_mask = np.ones((h, w), dtype=bool)

        depth, rgb, mask = composite_mesh_fg_bg(
            fg_depth, fg_rgb, fg_mesh_mask, bg_depth, bg_rgb, bg_hit_mask
        )

        # Floor row (bottom) never in mesh mask -> BG depth/color
        self.assertTrue(np.all(depth[3, :] == 2.0))
        self.assertTrue(np.all(rgb[3, :, 2] == 255))

        # Body pixels use FG
        self.assertEqual(depth[1, 1], 2.0)
        self.assertEqual(rgb[1, 1, 0], 255)
        self.assertTrue(mask[1, 1])

    def test_invalid_fg_depth_falls_back_to_bg(self):
        h, w = 2, 2
        fg_depth = np.array([[np.nan, 1.0], [1.0, 1.0]], dtype=np.float32)
        bg_depth = np.full((h, w), 5.0, dtype=np.float32)
        fg_rgb = np.full((h, w, 3), 10, dtype=np.uint8)
        bg_rgb = np.full((h, w, 3), 20, dtype=np.uint8)
        fg_mesh_mask = np.ones((h, w), dtype=bool)
        bg_hit_mask = np.ones((h, w), dtype=bool)

        depth, rgb, mask = composite_mesh_fg_bg(
            fg_depth, fg_rgb, fg_mesh_mask, bg_depth, bg_rgb, bg_hit_mask
        )

        self.assertEqual(depth[0, 0], 5.0)
        self.assertTrue(np.all(rgb[0, 0] == 20))
        self.assertEqual(depth[1, 1], 1.0)
        self.assertTrue(mask[0, 0])


class TestCompositeMeshPartialFgBg(unittest.TestCase):
    def test_closer_partial_overrides_mesh_depth(self):
        h, w = 2, 2
        mesh_depth = np.full((h, w), 3.0, dtype=np.float32)
        partial_depth = np.full((h, w), 2.0, dtype=np.float32)
        bg_depth = np.full((h, w), 8.0, dtype=np.float32)
        mesh_rgb = np.full((h, w, 3), 10, dtype=np.uint8)
        partial_rgb = np.full((h, w, 3), 40, dtype=np.uint8)
        bg_rgb = np.full((h, w, 3), 90, dtype=np.uint8)
        mesh_mask = np.ones((h, w), dtype=bool)
        partial_hit = np.array([[True, False], [False, True]], dtype=bool)
        bg_hit = np.ones((h, w), dtype=bool)

        depth, rgb, mask = composite_mesh_partial_fg_bg(
            mesh_depth, mesh_rgb, mesh_mask,
            partial_depth, partial_rgb, partial_hit,
            bg_depth, bg_rgb, bg_hit,
        )
        self.assertEqual(depth[0, 0], 2.0)
        self.assertTrue(np.all(rgb[0, 0] == 40))
        self.assertEqual(depth[0, 1], 3.0)
        self.assertTrue(np.all(rgb[0, 1] == 10))
        self.assertTrue(mask.all())

    def test_partial_outside_mesh_becomes_fg(self):
        h, w = 2, 2
        mesh_depth = np.full((h, w), 3.0, dtype=np.float32)
        partial_depth = np.full((h, w), 2.5, dtype=np.float32)
        bg_depth = np.full((h, w), 9.0, dtype=np.float32)
        mesh_rgb = np.full((h, w, 3), 10, dtype=np.uint8)
        partial_rgb = np.full((h, w, 3), 55, dtype=np.uint8)
        bg_rgb = np.full((h, w, 3), 99, dtype=np.uint8)
        mesh_mask = np.array([[True, False], [False, False]], dtype=bool)
        partial_hit = np.array([[False, True], [False, False]], dtype=bool)
        bg_hit = np.ones((h, w), dtype=bool)

        depth, rgb, _ = composite_mesh_partial_fg_bg(
            mesh_depth, mesh_rgb, mesh_mask,
            partial_depth, partial_rgb, partial_hit,
            bg_depth, bg_rgb, bg_hit,
        )
        self.assertEqual(depth[0, 1], 2.5)
        self.assertTrue(np.all(rgb[0, 1] == 55))
        self.assertEqual(depth[1, 1], 9.0)


class TestPointCloudRendererMeshConfig(unittest.TestCase):
    def test_from_config_enables_mesh_raster_by_default(self):
        from utils.config import Config
        from core.rendering import PointCloudRenderer

        config = Config('configs/default.yaml')
        renderer = PointCloudRenderer.from_config(config)
        self.assertTrue(renderer.use_mesh_raster_depth)
        self.assertEqual(renderer.fg_compositing, 'mesh_mask')
        self.assertFalse(renderer.include_partial_fg_splat)
        self.assertIsNotNone(renderer.smplx_repo_root)

    def test_from_config_mesh_mask_partial(self):
        from utils.config import Config
        from core.rendering import PointCloudRenderer

        config = Config('configs/default.yaml')
        config.update('stage_1.rendering.fg_compositing', 'mesh_mask_partial')
        renderer = PointCloudRenderer.from_config(config)
        self.assertTrue(renderer.include_partial_fg_splat)


if __name__ == '__main__':
    unittest.main()
