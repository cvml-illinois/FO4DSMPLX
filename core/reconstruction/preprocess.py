"""Backend-specific image preprocessing for reconstruction."""

from __future__ import annotations

from typing import List, Tuple

import torch

from core.reconstruction.schema import PreprocessInfo
from utils.image_loader import (
    load_and_preprocess_images_aspect_ratio,
    load_and_preprocess_masks_aspect_ratio,
)


def preprocess_vggt(
    image_paths: List[str],
    mask_paths: List[str],
    *,
    target_long_edge: int = 518,
    divisor: int = 14,
) -> PreprocessInfo:
    """VGGT preprocessing: long edge -> target, pad to divisor (default patch 14)."""
    images, padded_sizes, scaled_sizes, original_sizes, pad_coords = \
        load_and_preprocess_images_aspect_ratio(
            image_paths, target_long_edge=target_long_edge, divisor=divisor
        )
    masks, _, _, _, _ = load_and_preprocess_masks_aspect_ratio(
        mask_paths, target_long_edge=target_long_edge, divisor=divisor
    )
    return PreprocessInfo(
        padded_sizes=padded_sizes,
        scaled_sizes=scaled_sizes,
        original_sizes=original_sizes,
        pad_coords=pad_coords,
        images_padded=images,
        masks_padded=masks,
    )


def preprocess_vggt_omega(
    image_paths: List[str],
    mask_paths: List[str],
    *,
    target_long_edge: int = 512,
    divisor: int = 16,
) -> PreprocessInfo:
    """VGGT-Omega preprocessing: long edge -> target, pad to patch size 16.

    Uses the same aspect-ratio-preserving pipeline as VGGT but with Omega's
    patch-size constraint. This keeps mask alignment and postprocess crop/resize
    logic identical across backends.
    """
    if target_long_edge % divisor != 0:
        raise ValueError(
            f'VGGT-Omega target_long_edge ({target_long_edge}) must be divisible by '
            f'patch size ({divisor}).'
        )
    return preprocess_vggt(
        image_paths,
        mask_paths,
        target_long_edge=target_long_edge,
        divisor=divisor,
    )


def preprocess_vggt_omega_native(
    image_paths: List[str],
    mask_paths: List[str],
    *,
    image_resolution: int = 512,
    mode: str = 'balanced',
    patch_size: int = 16,
) -> PreprocessInfo:
    """Use official vggt_omega load_and_preprocess_images when available.

    Masks are resized/padded independently to match the resulting image tensor
    shapes. Falls back to aspect-ratio preprocessing on ImportError.
    """
    try:
        from vggt_omega.utils.load_fn import load_and_preprocess_images
    except ImportError:
        return preprocess_vggt_omega(
            image_paths,
            mask_paths,
            target_long_edge=image_resolution,
            divisor=patch_size,
        )

    images = load_and_preprocess_images(
        image_paths,
        mode=mode,
        image_resolution=image_resolution,
        patch_size=patch_size,
    )
    N, _, H, W = images.shape
    masks = _load_masks_to_shape(mask_paths, (H, W))

    info = PreprocessInfo(
        padded_sizes=torch.tensor([[H, W]] * N, dtype=torch.int32).expand(N, -1).clone(),
        scaled_sizes=torch.tensor([[H, W]] * N, dtype=torch.int32).expand(N, -1).clone(),
        original_sizes=_original_sizes(image_paths),
        pad_coords=torch.zeros((N, 4), dtype=torch.int32),
        images_padded=images,
        masks_padded=masks,
    )
    return info


def _original_sizes(image_paths: List[str]) -> torch.Tensor:
    from PIL import Image
    sizes = []
    for path in image_paths:
        with Image.open(path) as img:
            w, h = img.size
            sizes.append([h, w])
    return torch.tensor(sizes, dtype=torch.int32)


def _load_masks_to_shape(mask_paths: List[str], target_hw: Tuple[int, int]) -> torch.Tensor:
    from PIL import Image
    from torchvision import transforms as TF

    H, W = target_hw
    to_tensor = TF.ToTensor()
    masks = []
    for path in mask_paths:
        mask = Image.open(path).convert('L').resize((W, H), Image.Resampling.NEAREST)
        masks.append(to_tensor(mask))
    return torch.stack(masks)
