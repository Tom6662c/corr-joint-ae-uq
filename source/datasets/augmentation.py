"""Kornia-based augmentations for distortion pipelines."""

from __future__ import annotations

from typing import Any

import torch
import kornia.augmentation as KAug

from .common import DataModule
from .distortion import DistortedDataset


def create_kornia_augmentation(
    *,
    brightness: float = 0.2,
    contrast: float = 0.1,
    saturation: float = 0.1,
    hue: float = 0.05,
    color_p: float = 0.5,
    horizontal_flip_p: float = 0.5,
    rotation_degrees: tuple[float, float] = (-5.0, 5.0),
    rotation_p: float = 0.7,
    translate: tuple[float, float] = (0.02, 0.02),
    scale: tuple[float, float] = (0.95, 1.05),
    affine_p: float = 0.75,
    crop_size: tuple[int, int] | None = None,
    include_mask: bool = False,
    same_on_batch: bool = False,
) -> tuple[KAug.AugmentationBase2D | None, KAug.AugmentationSequential]:
    """Create Kornia augmentations: optional color (input only) and geometric (joint).

    Photometric (ColorJiggle) is applied to the input tensor only. Geometric
    augmentations (flip, rotation, affine, crop) are applied jointly to keep
    spatial alignment. Returns (color_aug, geometric_sequential); apply color_aug
    to the input first, then geometric_sequential to (input, output, mask?).

    Mask handling for geometric augmentations:
    - When a mask is provided and include_mask is True, the mask is combined with
      a validity (ones) channel and both are transformed. The output mask is
      the transformed dataset mask with newly added (padded) pixels forced to
      background (0), so the loss never evaluates those pixels.
    - When mask_validity_if_none is True and no mask is provided, a full-ones
      validity mask is created before geometric augmentation and transformed
      together with input and target. After augmentation, pixels that were padded
      (e.g. rotation corners) are 0 in this mask, so the loss ignores them.

    Args:
        brightness: Brightness jitter range for ColorJiggle.
        contrast: Contrast jitter range for ColorJiggle.
        saturation: Saturation jitter range for ColorJiggle.
        hue: Hue jitter range for ColorJiggle.
        color_p: Probability of applying ColorJiggle.
        horizontal_flip_p: Probability of RandomHorizontalFlip.
        rotation_degrees: Rotation angle range (min, max) in degrees.
        rotation_p: Probability of RandomRotation.
        translate: Translation range (x, y) as fraction of image size.
        scale: Scale range (min, max).
        affine_p: Probability of RandomAffine.
        crop_size: If set, apply RandomCrop to this size. If None, no crop.
        include_mask: If True, add "mask" to data_keys for geometric augmentations.
        mask_validity_if_none: If True, add "mask" to data_keys and create a
            full-ones validity mask when the dataset does not provide one, so that
            augmented padding pixels are masked out from the loss.
        same_on_batch: Apply same augmentation to all samples in the batch.

    Returns:
        Tuple of (color_aug, geometric_sequential). color_aug has no data_keys
        and is applied to the input tensor only; geometric_sequential uses
        data_keys and is applied to (input, output[, mask]).
    """
    geo_keys = ["input", "image"]  # input + target; Kornia has no "output" key
    if include_mask:
        geo_keys.append("mask")

    # Photometric: input only (ColorJiggle does not accept data_keys in this API)
    color_aug = KAug.ColorJiggle(
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        hue=hue,
        p=color_p,
    )

    # data_keys is set on the container only (not on each module in this API)
    modules: list[KAug.AugmentationBase2D] = [
        KAug.RandomHorizontalFlip(p=horizontal_flip_p),
        KAug.RandomRotation(degrees=rotation_degrees, p=rotation_p),
        KAug.RandomAffine(
            degrees=0,
            translate=translate,
            scale=scale,
            p=affine_p,
        ),
    ]
    if crop_size is not None:
        modules.append(KAug.RandomCrop(size=crop_size, p=1.0))

    geo_aug = KAug.AugmentationSequential(
        *modules,
        data_keys=geo_keys,
        same_on_batch=same_on_batch,
    )
    return color_aug, geo_aug


class AugmentedDistortion(DistortedDataset):
    """Alternative to DistortedDataset that adds Kornia augmentations during training.

    Same interface as DistortedDataset (takes dataset directly) but applies
    Kornia augmentations in process_batch when self.training is True.
    """

    def __init__(
        self,
        dataset: DataModule,
        augmentation: (
            KAug.AugmentationSequential
            | tuple[
                KAug.AugmentationBase2D | None,
                KAug.AugmentationSequential,
            ]
            | None
        ) = None,
        mask_validity_if_none: bool = True,
        **kwargs: Any,
    ):
        """Initialize as DistortedDataset, plus Kornia augmentation.

        Args:
            dataset: DataModule (same as DistortedDataset).
            augmentation: If None, uses create_kornia_augmentation(). If a tuple
                (color_aug, geometric_sequential), use those. If a single
                AugmentationSequential, use it for the full pipeline.
            mask_validity_if_none: When True and the geometric augmentation
                expects a mask (data_keys includes "mask"), create a full-ones
                validity mask when the dataset does not provide one. The
                transformed mask then has 0 at padded pixels so the loss
                ignores them.
            **kwargs: Passed to DistortedDataset (in_channels, out_channels, etc.).
        """
        super().__init__(dataset=dataset, **kwargs)
        self._mask_validity_if_none = mask_validity_if_none
        if augmentation is None:
            color_aug, geo_aug = create_kornia_augmentation(
                include_mask=mask_validity_if_none
            )
            self._color_aug = color_aug
            self._geo_aug = geo_aug
        elif isinstance(augmentation, tuple):
            self._color_aug, self._geo_aug = augmentation
        else:
            self._color_aug = None
            self._geo_aug = augmentation

    def process_batch(
        self, batch: tuple[Any, ...], device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Process batch: extract (x_distorted, x_org, mask), optionally augment."""
        from .. import utils

        batch = utils.move_to_device(batch, device)
        x_distorted, x_org, mask = super().process_batch(batch, device)

        if self.training and self._geo_aug is not None:
            x_distorted, x_org, mask = self._apply_augmentation(
                x_distorted, x_org, mask
            )

        return x_distorted, x_org, mask

    def _apply_augmentation(
        self,
        x_distorted: torch.Tensor,
        x_org: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply Kornia: color on input, then geometric on all."""
        if self._color_aug is not None:
            x_distorted = self._color_aug(x_distorted)
        if mask is not None or self._mask_validity_if_none:
            if mask is not None:
                float_mask = mask.float()
            else:
                float_mask = torch.ones_like(x_org, dtype=torch.float)
            augmented_x_distorted, augmented_x_org, augmented_float_mask = (
                self._geo_aug(x_distorted, x_org, float_mask)
            )
            augmented_mask = augmented_float_mask > 0.5
        else:
            augmented_mask = None
            augmented_x_distorted, augmented_x_org = self._geo_aug(x_distorted, x_org)
        return augmented_x_distorted, augmented_x_org, augmented_mask
