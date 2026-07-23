"""Tests for official VGGT-Omega scene filtering helpers."""

from __future__ import annotations

import unittest

import numpy as np

from core.reconstruction.omega_official import (
    OmegaOfficialFilterConfig,
    apply_depth_edge_to_confidence,
    depth_edge,
    filter_scene_arrays,
)


class TestOmegaOfficialFilters(unittest.TestCase):
    def test_depth_edge_flags_discontinuity(self):
        depth = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, 5.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        edges = depth_edge(depth, rtol=0.03)
        self.assertTrue(edges[1, 1])
        self.assertGreater(edges.sum(), 0)

    def test_apply_depth_edge_zeros_confidence(self):
        depth = np.ones((1, 3, 3), dtype=np.float32)
        depth[0, 1, 1] = 10.0
        conf = np.ones((1, 3, 3), dtype=np.float32)
        filtered = apply_depth_edge_to_confidence(depth, conf, rtol=0.03)
        self.assertEqual(filtered[0, 1, 1], 0.0)
        self.assertLess(filtered.sum(), conf.sum())

    def test_filter_scene_arrays_percentile(self):
        pts = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.float32)
        cols = np.ones((3, 3), dtype=np.float32) * 0.5
        conf = np.array([1.0, 5.0, 10.0], dtype=np.float32)
        cfg = OmegaOfficialFilterConfig(conf_percentile=50.0)
        out_pts, out_cols, out_conf = filter_scene_arrays(pts, cols, conf, cfg)
        self.assertGreaterEqual(len(out_pts), 1)
        self.assertEqual(len(out_pts), len(out_cols))
        self.assertTrue((out_conf >= out_conf.min()).all())


if __name__ == '__main__':
    unittest.main()
