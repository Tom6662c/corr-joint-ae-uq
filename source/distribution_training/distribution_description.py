# %%
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import string
import numpy as np
import torch
from einops.layers.torch import Rearrange
import torch.distributions as D

from collections.abc import Callable

from .parameter_description import ParametersetDescription
from .distribution_creation import (
    CreateDistributionFunction,
    create_distribution_dict,
)


def get_data_reduction(data_shape: tuple[int, ...]) -> str:
    """Get einops pattern for data reduction.

    Args:
        data_shape: Shape of data.

    Returns:
        Einops reduction pattern string.
    """
    data_dim_string = " ".join(str(i) for i in data_shape)
    return f"... {data_dim_string} -> ..."


def get_cov_factor_flattening(data_shape: tuple[int, ...]) -> Rearrange:
    """Create einops Rearrange for flattening covariance factors.

    Args:
        data_shape: Shape of data.

    Returns:
        Rearrange layer for flattening covariance factors.
    """
    letters = string.ascii_lowercase[: len(data_shape)]
    data_dim_string = " ".join(letters)
    return Rearrange(
        f"... r {data_dim_string} -> ... ({data_dim_string}) r",
        **dict(zip(letters, data_shape, strict=True)),
    )


@dataclass
class DistributionDescription:
    """Description of how to create a distribution from parameters.

    Specifies the distribution type, parameter handling, and transformations.
    """

    name: str
    parameterset_description: ParametersetDescription
    mask_log_prob_correction_name: str = "default_mask_log_prob_correction"
    kwargs: Sequence[tuple[str, Any]] = ()
    detach_indices_or_names: Sequence[int | str] = ()
    affine_transform: bool = True
    evaluation_function_name: str | None = None  # Set by factory: "lrd", "d", "m", etc.

    def get_parameter_tuple(
        self, *distribution_tuple: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Get parameter tuple with detached parameters.

        Args:
            *distribution_tuple: Parameter tensors.

        Returns:
            Named tuple of detached parameters.
        """
        detached_distribution_tuple = self.parameterset_description.detach_parameters(
            distribution_tuple, self.detach_indices_or_names
        )
        return self.parameterset_description.namedtuple(*detached_distribution_tuple)

    def get_transformed_parameters(
        self,
        *distribution_tuple: torch.Tensor,
        data_shape: tuple[int, ...],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """Get transformed parameters ready for distribution creation.

        Args:
            *distribution_tuple: Parameter tensors.
            data_shape: Shape of data.
            **kwargs: Additional arguments.

        Returns:
            Named tuple of transformed parameters.
        """
        detached_distribution_tuple = self.parameterset_description.detach_parameters(
            distribution_tuple, self.detach_indices_or_names
        )
        return self.get_parameter_tuple(
            *self.distribution_function.reshape_parameters(
                *detached_distribution_tuple,
                data_shape=data_shape,
            )
        )

    def get_transformed_target(
        self, target: torch.Tensor, data_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Transform target to distribution space.

        Args:
            target: Ground truth target tensor.
            data_shape: Shape of data.

        Returns:
            Transformed target tensor.
        """
        if self.affine_transform:
            raw_target = self.parameterset_description.affine_transform.inv(target)
        else:
            raw_target = target

        return self.distribution_function.reshape_target(
            raw_target,
            data_shape=data_shape,
        )

    def create_distribution(
        self,
        *distribution_tuple: torch.Tensor,
        data_shape: tuple[int, ...],
        svd_rotation: bool = False,
        fallback_svd_rotation: bool = False,
        **kwargs: Any,
    ) -> D.Distribution:
        """Create distribution from parameters.

        Args:
            *distribution_tuple: Parameter tensors.
            data_shape: Shape of data.
            **kwargs: Additional arguments for distribution creation.

        Returns:
            Created distribution.
        """
        detached_distribution_tuple = self.parameterset_description.detach_parameters(
            distribution_tuple, self.detach_indices_or_names
        )

        combined_kwargs = {
            **kwargs,
            **dict(self.kwargs),
        }
        try:
            distribution = self.distribution_function(
                *detached_distribution_tuple,
                data_shape=data_shape,
                svd_rotation=svd_rotation,
                **combined_kwargs,
            )
        except (ValueError, RuntimeError) as e:
            if not svd_rotation and fallback_svd_rotation:
                distribution = self.distribution_function(
                    *detached_distribution_tuple,
                    data_shape=data_shape,
                    svd_rotation=True,
                    **combined_kwargs,
                )
            else:
                raise e
        if self.affine_transform:
            distribution = self.parameterset_description.affine_transformation(
                distribution
            )

        return distribution

    def fallback_log_prob(
        self,
        *distribution_tuple: torch.Tensor,
        data_shape: tuple[int, ...],
        fallback_value: torch.Tensor = torch.nan,
    ) -> torch.Tensor:
        """Fall back log probability calculation.

        Args:
            *distribution_tuple: Parameter tensors.
            data_shape: Shape of data.

        Returns:
            Log probability.
        """

        detached_distribution_tuple = self.parameterset_description.detach_parameters(
            distribution_tuple, self.detach_indices_or_names
        )
        mean_pred = detached_distribution_tuple[0]
        shape = self.parameterset_description.flat_event_shape(mean_pred).shape[:1]
        return mean_pred.new_full(shape, fallback_value)

    @property
    def distribution_function(self) -> CreateDistributionFunction:
        """Get distribution creation function."""
        return create_distribution_dict[self.name]

    @property
    def parameter_gradient_indicators(self) -> list[bool]:
        """Get indicators for which parameters should have gradients.

        Returns:
            List of boolean indicators.
        """
        detach_array = np.array(
            self.parameterset_description.detach_indicator_list(
                self.detach_indices_or_names
            )
        )
        usage_array = np.array(self.distribution_function.detach_indicators)

        return np.logical_not(np.logical_or(detach_array, usage_array).tolist())

    @property
    def num_parameters(self) -> int:
        """Get the number of parameters in this distribution.

        Returns:
            Number of parameters.
        """
        return len(self.parameterset_description.parameter_tuple)

    def _get_base_distribution_name(self) -> str:
        """Get the base distribution name without suffix modifications.

        Removes suffixes like '_ignore_last_1' to get the core distribution type.

        Returns:
            Base distribution name.
        """
        name = self.name
        # Remove '_ignore_last_N' suffix if present
        if "_ignore_last_" in name:
            name = name.split("_ignore_last_")[0]
        return name

    def get_evaluation_function(self) -> Callable[..., Any]:
        """Get the appropriate evaluation function for this distribution.

        Uses the evaluation_function_name set by the factory, with fallback to
        name-based pattern matching for backward compatibility.

        The returned function is unified and accepts an optional sampled_masked_prediction_parts
        parameter to handle both deterministic and sampled evaluation.

        Returns:
            The unified evaluation function to use for this distribution type.

        Raises:
            ValueError: If the evaluation function cannot be determined.
        """
        # Lazy import to avoid circular dependency at module level
        from ..distribution_evaluation import (
            eval_lrd,
            eval_d,
            eval_m,
        )

        # Use explicit evaluation function name if set by factory
        if self.evaluation_function_name is not None:
            eval_name = self.evaluation_function_name
            eval_func_map = {
                "lrd": eval_lrd,
                "d": eval_d,
                "m": eval_m,
            }

            if eval_name in eval_func_map:
                return eval_func_map[eval_name]
            else:
                raise ValueError(
                    f"Unknown evaluation function name: {eval_name}. "
                    f"Expected one of: {list(eval_func_map.keys())}"
                )

        # Fallback to pattern matching for backward compatibility
        base_name = self._get_base_distribution_name()

        if (
            "diag_plus_lr" in base_name
            or "lr_plus" in base_name
            or "ignore_fix_diag_plus_lr" in base_name
        ):
            eval_func = eval_lrd
        elif "diag" in base_name and not base_name.endswith("fix_diag"):
            eval_func = eval_d
        elif base_name.endswith("fix_diag"):
            eval_func = eval_m
        else:
            raise ValueError(
                f"Unknown distribution name pattern: {base_name}. "
                f"Cannot determine evaluation function. "
                f"Either set evaluation_function_name in DistributionDescription "
                f"or use a recognized name pattern."
            )

        return eval_func
