import torch
from einops import rearrange

from .. import utils


class VisualizationBase:
    vmap = True

    def visualize_distorted(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Visualize distorted input.

        Args:
            subset: Dataset subset name.
            x: Distorted tensor.

        Returns:
            Visualization tensor with batch dimension added.
        """
        if x is None:
            return None
        restored = self.naive_restore(x)
        if mask is not None:
            restored = torch.where(mask, restored.new_zeros(()), restored)
        return restored.unsqueeze(0)

    def visualize_restored_normalized(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Visualize restored input.

        Args:
            subset: Dataset subset name.
            x: Restored tensor.

        Returns:
            Visualization tensor with batch dimension added.
        """
        return None if x is None else x.unsqueeze(0)

    def visualize_restored(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Visualize restored input."""
        return self.visualize_restored_normalized(subset, x, mask)

    def visualize_offset_normalized(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        new_x = (
            x if mask is None or x is None else torch.where(mask, x, x.new_zeros(()))
        )
        return self.visualize_restored_normalized(subset, new_x, mask)

    def visualize_offset_centered(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        if x is None:
            return None
        new_x = x if mask is None else torch.where(mask, x, x.new_zeros(()))
        return self.visualize_offset_normalized(
            subset, utils.centered_to_positive(new_x), mask
        )

    def visualize_offset(
        self,
        subset: str,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        quantile: None | float = None,
    ) -> torch.Tensor:
        """Visualize offset/error between original and restored.

        Args:
            subset: Dataset subset name.
            x: Offset tensor.

        Returns:
            Scaled visualization tensor.
        """
        new_x = x if mask is None else torch.where(mask, x, x.new_zeros(()))
        scaled_image = utils.scale_img_centered(new_x, quantile)
        return self.visualize_offset_centered(subset, scaled_image, mask)

    def visualize_uncertainty_normalized(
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
        # new_x = x if mask is None else torch.where(mask, x, x.new_zeros(()))
        return self.visualize_restored_normalized(subset, x, mask)

    def visualize_uncertainty(
        self,
        subset: str,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        quantile: None | float = None,
    ) -> torch.Tensor:
        """Visualize uncertainty estimates.

        Args:
            subset: Dataset subset name.
            x: Uncertainty tensor.
            mask: Optional mask tensor to filter uncertainty values.

        Returns:
            Visualization tensor of uncertainty.
        """
        new_x = x if mask is None else torch.where(mask, x, x.new_zeros(()))
        scaled_image = utils.scale_img_positive(new_x, quantile)
        return self.visualize_uncertainty_normalized(subset, scaled_image, mask)

    def visualize_extras(
        self, subset: str, device: torch.device | None = None
    ) -> torch.Tensor | None:
        """Visualize extras.

        Args:
            subset: Dataset subset name.

        Returns:
            Visualization tensor of extras.
        """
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
        quantile: None | float = None,
        flip_sign: bool = False,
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
        x_flipped = -x if flip_sign else x

        if self.vmap:
            retval_raw = torch.vmap(
                lambda volume: self.visualize_offset(subset, volume, mask, quantile),
                1,
                0,
            )(x_flipped)

            raw_uncertainty = rearrange(retval_raw, "r c ... -> (r c) ...")
        else:
            retval_raw = [
                self.visualize_offset(subset, col, mask, quantile)
                for col in torch.unbind(x_flipped, 1)
            ]

            raw_uncertainty = None if retval_raw[0] is None else torch.cat(retval_raw)

        return raw_uncertainty

    def visualize_rotated_uncertainty_factors(
        self,
        subset: str,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        quantile: None | float = None,
        flip_sign: bool = False,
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
            self.visualize_uncertainty_factors(
                subset, rotated, mask, quantile, flip_sign
            ),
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

    def prepare_storage(self, subset: str, x: torch.Tensor) -> torch.Tensor:
        """Prepare tensor for storage.

        Args:
            subset: Dataset subset name (e.g., 'train', 'val', 'test').
            x: Input tensor.

        Returns:
            Prepared tensor (by default, returns input unchanged).
        """
        return x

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

    @property
    def name_visualization_extras(self) -> str | None:
        """Name for extras visualization.

        Returns:
            Name string (defaults to restored visualization name).
        """
        return None
