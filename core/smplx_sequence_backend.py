"""Factory for SMPL-X sequence estimation (SMPLest-X only)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from utils.config import Config


@runtime_checkable
class SmplxSequenceBackend(Protocol):
    """Common interface for per-frame SMPL-X estimation."""

    def validate_setup(self, data_dir: str, frame_ids=None) -> None:
        ...

    def process_all_frames(
        self,
        data_dir: str,
        num_frames=None,
        allow_partial_fits: bool = False,
    ) -> None:
        ...


def get_smplx_backend_name(config) -> str:
    if not isinstance(config, Config):
        config = Config(config)
    return str(config.get('stage_1.smplx.backend', 'smplest_x')).lower()


def create_smplx_backend(config) -> SmplxSequenceBackend:
    """Instantiate the SMPLest-X sequence backend."""
    if not isinstance(config, Config):
        config = Config(config)

    backend = get_smplx_backend_name(config)
    if backend in ('smplest_x', 'smplest-x', 'smplest'):
        from core.smplx_estimator import SMPLestXEstimator
        return SMPLestXEstimator.from_config(config)

    raise ValueError(
        f"Unknown stage_1.smplx.backend '{backend}'. "
        f"FO4DSMPLX supports only: smplest_x"
    )


def backend_display_name(config) -> str:
    return 'SMPLestXEstimator'
