"""Factory for reconstruction backends (unused in human-only path).

Monocular lifting uses ``core.reconstruction.monocular_factory`` instead.
This module remains as a thin stub so legacy imports do not break.
"""

from __future__ import annotations

from typing import Any, Dict

from core.reconstruction.backends.base import ReconstructionBackend
from core.reconstruction.backends.vggt_omega import VGGTOmegaBackend


def create_reconstruction_backend(config: Any) -> ReconstructionBackend:
    """Build a reconstruction backend — human-only FO4DSMPLX uses Omega only.

    Prefer ``create_monocular_lifting_backend`` for Stage 1 monocular lift.
    """
    from utils.config import Config
    if not isinstance(config, Config):
        config = Config(config)

    device = config.get('common.device', 'cuda')
    omega_cfg = _omega_config(config)
    return VGGTOmegaBackend(
        device=device,
        checkpoint=omega_cfg.get('checkpoint'),
        variant=omega_cfg.get('variant', '1B-512'),
        image_resolution=omega_cfg.get('image_resolution', 512),
        preprocess_mode=omega_cfg.get('preprocess_mode', 'aspect_ratio'),
        patch_size=omega_cfg.get('patch_size', 16),
        enable_alignment=omega_cfg.get('enable_alignment', False),
    )


def _omega_config(config: Any) -> Dict[str, Any]:
    keys = (
        'checkpoint', 'variant', 'image_resolution', 'preprocess_mode',
        'patch_size', 'enable_alignment',
    )
    out = {}
    for key in keys:
        val = config.get(f'stage_1.background.vggt_omega.{key}')
        if val is None:
            val = config.get(f'stage_1.foreground.vggt_omega.{key}')
        if val is not None:
            out[key] = val
    if 'image_resolution' not in out:
        out['image_resolution'] = config.get('stage_1.background.target_long_edge', 512)
    return out


def list_backends():
    return ['vggt_omega']
