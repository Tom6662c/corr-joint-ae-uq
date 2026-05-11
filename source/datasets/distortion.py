from functools import partial
from collections.abc import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat, rearrange

from .. import utils
from .common import DataModule


## Distortion models
## =================
class DistortionBase(nn.Module):
    """Base class for distortion models.

    This class provides a common interface for various image distortion operations
    such as denoising, inpainting, colorization, and super-resolution. Subclasses
    should implement the `distort` method to define their specific distortion behavior.
    """

    def distort(self, x: torch.Tensor, random_seed: int | None = None) -> torch.Tensor:
        """Apply distortion to input tensor.

        Args:
            x: Input tensor to be distorted.
            random_seed: Optional random seed for reproducible distortions.

        Returns:
            Distorted tensor.

        Raises:
            NotImplementedError: Must be implemented in subclasses.
        """
        raise NotImplementedError("distort method must be implemented in subclasses")

    def target(self, x: torch.Tensor) -> torch.Tensor:
        """Get target tensor from input.

        Args:
            x: Input tensor.

        Returns:
            Target tensor (by default, returns input unchanged).
        """
        return x

    def forward(self, x: torch.Tensor, random_seed: int | None = None) -> torch.Tensor:
        """Forward pass applies distortion.

        Args:
            x: Input tensor.
            random_seed: Optional random seed for reproducible distortions.

        Returns:
            Distorted tensor.
        """
        return self.distort(x, random_seed=random_seed)

    def naive_restore(self, x: torch.Tensor) -> torch.Tensor:
        """Naive restoration of distorted input.

        Args:
            x: Distorted tensor.

        Returns:
            Naively restored tensor (by default, returns input unchanged).
        """
        return x

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project tensor onto the space of valid restorations.

        Args:
            x: Input tensor.

        Returns:
            Projected tensor (by default, returns input unchanged).
        """
        return x

    def prepare_storage(self, subset: str, x: torch.Tensor) -> torch.Tensor:
        """Prepare tensor for storage.

        Args:
            subset: Dataset subset name (e.g., 'train', 'val', 'test').
            x: Input tensor.

        Returns:
            Prepared tensor (by default, returns input unchanged).
        """
        return x

    def visualize_distorted(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Visualize distorted input.

        Args:
            subset: Dataset subset name.
            x: Distorted tensor.

        Returns:
            Visualization tensor with batch dimension added.
        """
        return self.naive_restore(x).unsqueeze(0)

    def visualize_restored(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Visualize restored input.

        Args:
            subset: Dataset subset name.
            x: Restored tensor.

        Returns:
            Visualization tensor with batch dimension added.
        """
        return x.unsqueeze(0)

    def visualize_offset(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Visualize offset/error between original and restored.

        Args:
            subset: Dataset subset name.
            x: Offset tensor.

        Returns:
            Scaled visualization tensor.
        """
        return utils.scale_img(x.unsqueeze(0))

    def visualize_uncertainty(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Visualize uncertainty estimates.

        Args:
            subset: Dataset subset name.
            x: Uncertainty tensor.
            mask: Optional mask tensor to filter uncertainty values.

        Returns:
            Visualization tensor of uncertainty.
        """
        uncertainty = x if mask is None else torch.where(mask, x, torch.zeros_like(x))
        uncertainty_mean = uncertainty.mean(
            dim=tuple(range(1, uncertainty.ndim)), keepdim=True
        )
        x = uncertainty * torch.where(uncertainty_mean > 0, 1, -1)
        return self.visualize_offset(subset, x)

    def visualize_extras(
        self, subset: str, device: torch.device | None = None
    ) -> torch.Tensor | None:
        """Return optional distortion-specific extra visualizations."""
        return None

    def rotate_uncertainty_factors(self, subset: str, x: torch.Tensor) -> torch.Tensor:
        """Rotate uncertainty factors using SVD.

        Args:
            subset: Dataset subset name.
            x: Uncertainty factors tensor.

        Returns:
            Rotated uncertainty factors tensor.
        """
        return utils.shaped_svd(x, batch_dimensions=1)

    def visualize_uncertainty_factors(
        self,
        subset: str,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        vmap: bool = True,
    ) -> torch.Tensor | None:
        """Visualize uncertainty factors.

        Args:
            subset: Dataset subset name.
            x: Uncertainty factors tensor.
            mask: Optional mask tensor.
            vmap: Whether to use vectorized map for efficiency.

        Returns:
            Visualization tensor of uncertainty factors, or None if visualization
            is not possible.
        """
        if vmap:
            retval_raw = torch.vmap(
                lambda volume: self.visualize_uncertainty(subset, volume, mask), 1, 0
            )(x)

            raw_uncertainty = rearrange(retval_raw, "r c ... -> (r c) ...")
        else:
            retval_raw = [
                self.visualize_uncertainty(subset, col, mask)
                for col in torch.unbind(x, 1)
            ]

            raw_uncertainty = None if retval_raw[0] is None else torch.cat(retval_raw)

        return raw_uncertainty

    def visualize_rotated_uncertainty_factors(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Visualize rotated uncertainty factors.

        Args:
            subset: Dataset subset name.
            x: Uncertainty factors tensor.
            mask: Optional mask tensor.

        Returns:
            Visualization tensor of rotated uncertainty factors, or None if
            visualization is not possible.
        """
        rotated, singular_values = self.rotate_uncertainty_factors(subset, x)
        return (
            self.visualize_uncertainty_factors(subset, rotated, mask),
            singular_values,
        )

    def visualize_mask(
        self,
        subset: str,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Visualize mask tensor.

        Args:
            subset: Dataset subset name.
            x: Input tensor.
            y: Target tensor.
            mask: Optional mask tensor.

        Returns:
            Visualization tensor of mask with batch dimension added, or None if
            mask is None.
        """
        return None if mask is None else mask.unsqueeze(0)

    @property
    def name_visualization_distorted(self) -> str | None:
        """Name for distorted visualization.

        Returns:
            Name string or None.
        """
        return None

    @property
    def name_visualization_restored(self) -> str | None:
        """Name for restored visualization.

        Returns:
            Name string or None.
        """
        return None

    @property
    def name_visualization_offset(self) -> str | None:
        """Name for offset visualization.

        Returns:
            Name string (defaults to restored visualization name).
        """
        return self.name_visualization_restored

    @property
    def name_visualization_uncertainty(self) -> str | None:
        """Name for uncertainty visualization.

        Returns:
            Name string (defaults to offset visualization name).
        """
        return self.name_visualization_offset

    @property
    def name_visualization_mask(self) -> str | None:
        """Name for mask visualization.

        Returns:
            Name string (defaults to restored visualization name).
        """
        return self.name_visualization_restored

    @property
    def name_visualization_uncertainty_factors(self) -> str | None:
        """Name for uncertainty factors visualization.

        Returns:
            Name string (defaults to uncertainty visualization name).
        """
        return self.name_visualization_uncertainty


class Denoising(DistortionBase):
    """Additive Gaussian noise distortion model.

    Applies Gaussian noise to input tensors with optional clipping to [0, 1] range.
    """

    def __init__(
        self,
        noise_std: float,
        clip_noise: bool = False,
    ):
        """Initialize denoising distortion model.

        Args:
            noise_std: Standard deviation of Gaussian noise to add.
            clip_noise: Whether to clip distorted values to [0, 1] range.
        """
        super().__init__()
        self.noise_std = noise_std
        self.clip_noise = clip_noise
        self.normalization = "linear"

    def distort(self, x: torch.Tensor, random_seed: int | None = None) -> torch.Tensor:
        """Apply Gaussian noise to input tensor.

        Args:
            x: Input tensor.
            random_seed: Optional random seed for reproducible noise.

        Returns:
            Tensor with Gaussian noise added.
        """
        with utils.EncapsulatedRandomState(random_seed):
            x_distorted = x + torch.randn_like(x) * self.noise_std
        if self.clip_noise:
            x_distorted = x_distorted.clamp(0, 1)
        return x_distorted


def gen_mask(
    shape: tuple[int, ...], top: int, bottom: int, left: int, right: int
) -> torch.Tensor:
    """Generate a binary mask tensor with a rectangular region set to 1.

    Args:
        shape: Shape tuple for the mask tensor (should have at least 3 dimensions).
        top: Top row index of the rectangular region (inclusive).
        bottom: Bottom row index of the rectangular region (inclusive).
        left: Left column index of the rectangular region (inclusive).
        right: Right column index of the rectangular region (inclusive).

    Returns:
        Binary mask tensor with zeros everywhere except the specified rectangular
        region which is set to 1.0.
    """
    mask = torch.zeros(shape)
    mask[:, top : (bottom + 1), left : (right + 1)] = 1.0
    return mask


class Inpainting(DistortionBase):
    """Inpainting distortion model that masks out regions of input.

    Replaces masked regions with a constant fill value, effectively removing
    information from those regions.
    """

    def __init__(self, mask: torch.Tensor, fill: float = 0.0):
        """Initialize inpainting distortion model.

        Args:
            mask: Binary mask tensor where 1 indicates regions to be masked out.
            fill: Fill value to use for masked regions.
        """
        super().__init__()
        self.fill = fill
        self.register_buffer("constant_mask", mask)
        self.normalization = "affine"

    def distort(self, x: torch.Tensor, random_seed: int | None = None) -> torch.Tensor:
        """Apply inpainting mask to input tensor.

        Args:
            x: Input tensor.
            random_seed: Optional random seed (not used, kept for interface compatibility).

        Returns:
            Tensor with masked regions filled with constant value.
        """
        x = x * (1 - self.constant_mask) + self.fill * self.constant_mask
        return x

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project tensor onto the masked region.

        Args:
            x: Input tensor.

        Returns:
            Tensor with only masked region values retained.
        """
        x = x * self.constant_mask
        return x

    def visualize_mask(
        self,
        subset: str,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Visualize the constant mask.

        Args:
            subset: Dataset subset name.
            x: Input tensor.
            y: Target tensor.
            mask: Optional mask tensor (ignored, uses constant_mask instead).

        Returns:
            Visualization tensor of the constant mask with batch dimension added.
        """
        return repeat(self.constant_mask, "... -> 1 b ...", b=x.shape[0])


class Colorization(DistortionBase):
    """Colorization distortion model that converts color images to grayscale.

    Removes color information by averaging across color channels, creating a
    grayscale image.
    """

    def __init__(self):
        """Initialize colorization distortion model."""
        super().__init__()
        self.normalization = "linear"

    def distort(self, x: torch.Tensor, random_seed: int | None = None) -> torch.Tensor:
        """Convert color image to grayscale by averaging channels.

        Args:
            x: Input color tensor (assumes color channel is at dimension -3).
            random_seed: Optional random seed (not used, kept for interface compatibility).

        Returns:
            Grayscale tensor with single channel.
        """
        x = x.mean(dim=-3, keepdim=True)
        return x

    def naive_restore(self, x: torch.Tensor) -> torch.Tensor:
        """Naively restore by replicating grayscale channel to RGB.

        Args:
            x: Grayscale tensor.

        Returns:
            Tensor with grayscale channel replicated to 3 channels.
        """
        return x.repeat_interleave(3, dim=-3)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project tensor by removing mean across channels.

        Args:
            x: Input tensor.

        Returns:
            Tensor with channel mean subtracted.
        """
        x = x - x.mean(dim=1, keepdim=True)
        return x


class SuperResolution(DistortionBase):
    """Super-resolution distortion model that downsamples images.

    Reduces image resolution by a given factor using average pooling, with
    optional noise addition.
    """

    def __init__(
        self,
        factor: int,
        noise_std: float = 0.0,
    ):
        """Initialize super-resolution distortion model.

        Args:
            factor: Downsampling factor (e.g., 2 means 2x downsampling).
            noise_std: Optional standard deviation of Gaussian noise to add after
                downsampling. If 0, no noise is added.
        """
        super().__init__()
        self.factor = factor
        self.noise_std = noise_std
        self.normalization = "linear"

    def distort(self, x: torch.Tensor, random_seed: int | None = None) -> torch.Tensor:
        """Downsample input tensor using average pooling.

        Args:
            x: Input high-resolution tensor.
            random_seed: Optional random seed for reproducible noise.

        Returns:
            Downsampled tensor, optionally with noise added.
        """
        # pylint: disable=not-callable
        x = F.avg_pool2d(x, self.factor)
        if self.noise_std > 0:
            with utils.EncapsulatedRandomState(random_seed):
                x = x + torch.randn_like(x) * self.noise_std
        return x

    def naive_restore(self, x: torch.Tensor) -> torch.Tensor:
        """Naively restore by upsampling using nearest neighbor interpolation.

        Args:
            x: Low-resolution tensor.

        Returns:
            Upsampled tensor using nearest neighbor interpolation.
        """
        return F.interpolate(x, scale_factor=self.factor, mode="nearest")

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project tensor onto the space of valid restorations.

        For noiseless super-resolution, projects by subtracting the projection
        onto the downsampled-upsampled space.

        Args:
            x: Input tensor.

        Returns:
            Projected tensor (only if noise_std == 0, otherwise returns input).
        """
        if self.noise_std == 0:
            # pylint: disable=not-callable
            x_down = F.avg_pool2d(x, self.factor)
            x_proj = F.interpolate(x_down, scale_factor=self.factor, mode="nearest")
            x = x - x_proj
        return x


class DistortedDataset(DistortionBase):
    """Wrapper distortion model that applies transforms to a base dataset.

    This class wraps another dataset and applies optional transforms to the
    distorted data, target, and mask components. It handles splitting input
    tuples/lists into their components and applying the appropriate transforms.
    """

    def __init__(
        self,
        dataset: DataModule | None = None,
        in_channels: int | None = None,
        out_channels: int | None = None,
        requires_mask: bool | None = None,
        data_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        target_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        mask_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        """Initialize distorted dataset wrapper.

        Args:
            dataset: Base dataset object to wrap.
            in_channels: Number of input channels. If None, uses dataset.in_channels.
            out_channels: Number of output channels. If None, uses dataset.out_channels.
            requires_mask: Whether mask is required. If None, mask is optional.
            data_transform: Optional transform function to apply to distorted data.
            target_transform: Optional transform function to apply to target data.
            mask_transform: Optional transform function to apply to mask data.
        """
        super().__init__()
        if in_channels is None:
            in_channels = dataset.in_channels
        if out_channels is None:
            out_channels = dataset.out_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization = "linear"
        self.dataset = dataset
        self.requires_mask = requires_mask
        self.data_transform = data_transform
        self.target_transform = target_transform
        self.mask_transform = mask_transform

    def split_distorted_target_mask(
        self, x: list[torch.Tensor] | tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Split input tuple/list into distorted, target, and mask components.

        Args:
            x: Input tuple or list containing [distorted, target?, mask?].

        Returns:
            Tuple of (distorted, target, mask) where target and mask may be None.

        Raises:
            AssertionError: If input is not a list/tuple or has invalid length.
        """
        assert isinstance(x, (list, tuple)), "Input must be a list or tuple."
        assert (
            int(self.requires_mask or 0) < len(x) <= 3
        ), "Input must have length 1, 2, or 3."
        distorted, *other = x

        if self.requires_mask is None:
            if len(other) == 2:
                target, mask = other
            elif len(other) == 1:
                (target,) = other
                mask = None
            else:
                target = None
                mask = None
        else:
            if self.requires_mask:
                *other, mask = other
            else:
                mask = None

            if len(other) > 0:
                (target,) = other
            else:
                target = None

        return distorted, target, mask

    def distort(
        self,
        x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        random_seed: int | None = None,
    ) -> torch.Tensor:
        """Apply distortion by extracting and transforming distorted component.

        Args:
            x: Input tensor or tuple/list containing [distorted, target?, mask?].
            random_seed: Optional random seed (not used for transforms currently).

        Returns:
            Distorted tensor, optionally transformed.
        """
        distorted, x, mask = self.split_distorted_target_mask(x)
        if self.data_transform is not None:
            distorted = self.data_transform(distorted)  # random seed missing
        return distorted

    def target(
        self, x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]
    ) -> torch.Tensor | None:
        """Extract and transform target component from input.

        Args:
            x: Input tensor or tuple/list containing [distorted, target?, mask?].

        Returns:
            Target tensor, optionally transformed, or None if not present.
        """
        distorted, x, mask = self.split_distorted_target_mask(x)
        if self.target_transform is not None and x is not None:
            x = self.target_transform(x)
        return x

    def mask(
        self, x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]
    ) -> torch.Tensor | None:
        """Extract and transform mask component from input.

        Args:
            x: Input tensor or tuple/list containing [distorted, target?, mask?].

        Returns:
            Mask tensor, optionally transformed, or None if not present.
        """
        distorted, x, mask = self.split_distorted_target_mask(x)
        if self.mask_transform is not None and mask is not None:
            mask = self.mask_transform(mask)
        return mask

    def forward(
        self,
        x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        random_seed: int | None = None,
    ) -> torch.Tensor:
        """Forward pass applies distortion.

        Args:
            x: Input tensor or tuple/list.
            random_seed: Optional random seed.

        Returns:
            Distorted tensor.
        """
        return self.distort(x, random_seed=random_seed)

    def naive_restore(self, x: torch.Tensor) -> torch.Tensor:
        """Naively restore using dataset's naive_restore method if available.

        Args:
            x: Distorted tensor.

        Returns:
            Naively restored tensor.
        """
        zero_img = x.new_zeros(x.shape[:1] + (self.out_channels,) + x.shape[2:])
        x_restored = getattr(self.dataset, "naive_restore", lambda x: zero_img)(x)
        return x_restored

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project tensor (no-op for this wrapper).

        Args:
            x: Input tensor.

        Returns:
            Input tensor unchanged.
        """
        return x

    def prepare_storage(self, subset: str, x: torch.Tensor) -> torch.Tensor:
        """Prepare tensor for storage using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Input tensor.

        Returns:
            Prepared tensor.
        """
        return getattr(self.dataset, "prepare_storage", lambda subset, x: x)(subset, x)

    def visualize_distorted(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Visualize distorted input using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Distorted tensor.

        Returns:
            Visualization tensor.
        """
        return getattr(
            self.dataset, "visualize_distorted", lambda subset, x, mask=None: x
        )(subset, x, mask)

    def visualize_restored(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Visualize restored input using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Restored tensor.

        Returns:
            Visualization tensor.
        """
        return getattr(
            self.dataset, "visualize_restored", lambda subset, x, mask=None: x
        )(subset, x, mask)

    def visualize_offset(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Visualize offset using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Offset tensor.

        Returns:
            Visualization tensor.
        """
        return getattr(
            self.dataset, "visualize_offset", lambda subset, x, mask=None: x
        )(subset, x, mask)

    def visualize_uncertainty(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Visualize uncertainty using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Uncertainty tensor.
            mask: Optional mask tensor.

        Returns:
            Visualization tensor.
        """

        def fallback(
            subset: str, x: torch.Tensor, mask: torch.Tensor | None
        ) -> torch.Tensor:
            return self.visualize_offset(subset, x)

        return getattr(self.dataset, "visualize_uncertainty", fallback)(subset, x, mask)

    def visualize_mask(
        self,
        subset: str,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Visualize mask using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Input tensor.
            y: Target tensor.
            mask: Optional mask tensor.

        Returns:
            Visualization tensor or None.
        """
        return getattr(self.dataset, "visualize_mask", lambda subset, x, y, mask: None)(
            subset, x, y, mask
        )

    def visualize_uncertainty_factors(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Visualize uncertainty factors using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Uncertainty factors tensor.
            mask: Optional mask tensor.

        Returns:
            Visualization tensor or None if subset is not visualizable.
        """
        if not self.dataset.is_subset_visualizable(subset):
            return None, None
        return getattr(
            self.dataset,
            "visualize_uncertainty_factors",
            partial(
                super().visualize_uncertainty_factors,
                vmap=self.dataset.uncertainty_is_vectorizable,
            ),
        )(subset, x, mask)

    def rotate_uncertainty_factors(
        self, subset: str, x: torch.Tensor
    ) -> torch.Tensor | None:
        """Rotate uncertainty factors using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Uncertainty factors tensor.

        Returns:
            Rotated tensor or None if subset is not visualizable.
        """
        if not self.dataset.is_subset_visualizable(subset):
            return None, None
        return getattr(
            self.dataset,
            "rotate_uncertainty_factors",
            super().rotate_uncertainty_factors,
        )(subset, x)

    def visualize_rotated_uncertainty_factors(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Visualize rotated uncertainty factors using dataset's method if available.

        Args:
            subset: Dataset subset name.
            x: Uncertainty factors tensor.
            mask: Optional mask tensor.

        Returns:
            Visualization tensor or None if subset is not visualizable.
        """
        if not self.dataset.is_subset_visualizable(subset):
            return None, None
        return getattr(
            self.dataset,
            "visualize_rotated_uncertainty_factors",
            super().visualize_rotated_uncertainty_factors,
        )(subset, x, mask)

    @property
    def name_visualization_distorted(self) -> str | None:
        """Name for distorted visualization.

        Returns:
            Name string from dataset or None.
        """
        return getattr(self.dataset, "name_visualization_distorted")

    @property
    def name_visualization_restored(self) -> str | None:
        """Name for restored visualization.

        Returns:
            Name string from dataset or None.
        """
        return getattr(self.dataset, "name_visualization_restored")
