"""Resolve SMPL-X mesh/joint sources for Sim(3) alignment (SMPLest-X)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_joints_from_mesh(mesh_cam: np.ndarray, j_regressor: np.ndarray) -> np.ndarray:
    """Regress joints from mesh vertices with the SMPL-X J_regressor."""
    mesh = np.asarray(mesh_cam, dtype=np.float64)
    regressor = np.asarray(j_regressor, dtype=np.float64)
    return (regressor @ mesh).astype(np.float32)


def resolve_effective_align_source(
    smplx: Dict[str, np.ndarray],
    align_source: str = 'auto',
) -> str:
    """Resolve ``align_source`` config to ``cam`` or ``canon``."""
    mode = str(align_source).lower()
    if mode == 'auto':
        if 'mesh_canon' in smplx:
            return 'canon'
        return 'cam'
    if mode in ('canon', 'canonical', 'canonicalized'):
        if 'mesh_canon' not in smplx:
            raise KeyError(
                'align_source=canon requires mesh_canon on the SMPL-X record; '
                'run scripts/1_2a_smplx_canonicalize.py first.'
            )
        return 'canon'
    if mode in ('whac_world', 'whac', 'world'):
        raise ValueError(
            f"align_source={align_source!r} is not supported in FO4DSMPLX "
            "(WHAC backend removed). Use 'cam', 'canon', or 'auto'."
        )
    return 'cam'


def resolve_mesh_for_alignment(
    smplx: Dict[str, np.ndarray],
    align_source: str = 'auto',
) -> np.ndarray:
    """Return the mesh used as Sim(3) source geometry during world alignment."""
    effective = resolve_effective_align_source(smplx, align_source)
    if effective == 'canon':
        return np.asarray(smplx['mesh_canon'], dtype=np.float64)
    return np.asarray(smplx['mesh_cam'], dtype=np.float64)


def resolve_joints_cam_for_alignment(
    smplx: Dict[str, np.ndarray],
    j_regressor: np.ndarray,
    align_source: str = 'auto',
) -> np.ndarray:
    """Return joints for Sim(3) estimation (same space as mesh source)."""
    effective = resolve_effective_align_source(smplx, align_source)
    if effective == 'canon':
        if 'joints_canon' in smplx:
            return np.asarray(smplx['joints_canon'], dtype=np.float32)
        return compute_joints_from_mesh(smplx['mesh_canon'], j_regressor)
    return np.asarray(smplx['joints_cam'], dtype=np.float32)


def resolve_joints_for_projection(
    smplx: Dict[str, np.ndarray],
    j_regressor: np.ndarray,
    align_source: str = 'auto',
) -> np.ndarray:
    """Return joints projected into the input image for DPG pointmap lookup.

    Canonical meshes are not in estimation-camera space — image projection uses
    raw ``joints_cam``. Prefer ``joint_source=vitpose`` with canon.
    """
    _ = j_regressor  # kept for call-site compatibility
    _ = resolve_effective_align_source(smplx, align_source)
    return np.asarray(smplx['joints_cam'], dtype=np.float32)
