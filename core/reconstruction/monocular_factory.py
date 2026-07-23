"""Factory for monocular scene lifting backends (background / DPG path)."""

from __future__ import annotations

from typing import Any, Dict

from core.reconstruction.backends.base import ReconstructionBackend
from core.reconstruction.backends.page4d_dpg import Page4dDpgBackend
from core.reconstruction.backends.vggt_omega import VGGTOmegaBackend

_MONOCULAR_BACKENDS = {
    'page4d_dpg': Page4dDpgBackend,
    'vggt_omega': VGGTOmegaBackend,
}


def create_monocular_lifting_backend(config: Any) -> ReconstructionBackend:
    """Build a monocular lifting backend from FreeOrbit4D config.

    Uses ``stage_1.background.lifting_backend`` (independent of foreground
    ``reconstruction_backend``). Canonical-object Omega and scene-lifting Omega
    must remain separate instances with separate config namespaces.
    """
    from utils.config import Config
    if not isinstance(config, Config):
        config = Config(config)

    backend_name = config.get('stage_1.background.lifting_backend', 'page4d_dpg')
    device = config.get('common.device', 'cuda')

    if backend_name not in _MONOCULAR_BACKENDS:
        raise ValueError(
            f'Unknown monocular lifting backend: {backend_name!r}. '
            f'Choices: {", ".join(_MONOCULAR_BACKENDS)}'
        )

    if backend_name == 'page4d_dpg':
        from core.pointcloud import reconstruction_preprocess_params_from_config
        target_long_edge, divisor = reconstruction_preprocess_params_from_config(
            config, for_background=True
        )
        return Page4dDpgBackend(
            device=device,
            checkpoint=config.get('stage_1.background.dpg.checkpoint'),
            target_long_edge=target_long_edge,
            divisor=divisor,
        )

    omega_cfg = _background_omega_config(config)
    return VGGTOmegaBackend(
        device=device,
        checkpoint=omega_cfg.get('checkpoint'),
        variant=omega_cfg.get('variant', '1B-512'),
        image_resolution=omega_cfg.get('image_resolution', 512),
        preprocess_mode=omega_cfg.get('preprocess_mode', 'balanced'),
        patch_size=omega_cfg.get('patch_size', 16),
        enable_alignment=omega_cfg.get('enable_alignment', False),
    )


def _background_omega_config(config: Any) -> Dict[str, Any]:
    keys = (
        'checkpoint', 'variant', 'image_resolution', 'preprocess_mode',
        'patch_size', 'enable_alignment',
    )
    out: Dict[str, Any] = {}
    for key in keys:
        val = config.get(f'stage_1.background.vggt_omega.{key}')
        if val is not None:
            out[key] = val
    if 'image_resolution' not in out:
        out['image_resolution'] = int(config.get('stage_1.background.target_long_edge', 512))
    return out


def list_monocular_lifting_backends():
    return list(_MONOCULAR_BACKENDS.keys())
