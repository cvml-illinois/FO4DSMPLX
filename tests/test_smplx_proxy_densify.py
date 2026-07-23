"""Unit tests for SMPL-X proxy densification helpers."""

from __future__ import annotations

import unittest

import numpy as np

from core.smplx_proxy import densify_mesh_points


class TestSmplxProxyDensify(unittest.TestCase):
    def test_densify_mesh_points_vertices_only(self):
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        points, n_verts, n_surf = densify_mesh_points(
            verts, faces, surface_samples=0, include_vertices=True
        )
        self.assertEqual(n_verts, 3)
        self.assertEqual(n_surf, 0)
        self.assertEqual(len(points), 3)

    def test_densify_mesh_points_adds_surface_samples(self):
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        points, n_verts, n_surf = densify_mesh_points(
            verts, faces, surface_samples=100, include_vertices=True, seed=0
        )
        self.assertEqual(n_verts, 3)
        self.assertEqual(n_surf, 100)
        self.assertEqual(len(points), 103)


if __name__ == '__main__':
    unittest.main()
