"""Reconstruction backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from core.reconstruction.schema import PreprocessInfo, ReconstructionOutput


class ReconstructionBackend(ABC):
    """Feed-forward multi-view reconstruction backend."""

    name: str = 'base'

    @abstractmethod
    def load(self) -> None:
        """Load model weights onto the configured device."""

    @abstractmethod
    def preprocess(
        self,
        image_paths: List[str],
        mask_paths: List[str],
    ) -> PreprocessInfo:
        """Backend-specific image/mask preprocessing."""

    @abstractmethod
    def infer(self, preprocess: PreprocessInfo) -> ReconstructionOutput:
        """Run feed-forward reconstruction on preprocessed images."""

    def supports_tracks(self) -> bool:
        """Whether this backend can produce point tracks."""
        return False

    def tracks_not_available_message(self) -> Optional[str]:
        if self.supports_tracks():
            return None
        return (
            f'{self.name} does not provide VGGT-style tracking features. '
            'FreeOrbit4D does not use tracks in the production pipeline; '
            'tracks=None is expected.'
        )

    def unload(self) -> None:
        """Release model weights and clear GPU cache (optional override)."""
        if hasattr(self, 'model'):
            self.model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
