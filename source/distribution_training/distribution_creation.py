# %%
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any
import string
import numpy as np
import torch
import torch.distributions as D
from einops import rearrange
from einops.layers.torch import Rearrange

from ..utils.tensors import shaped_svd_rotation


def get_data_flattening(data_shape: tuple[int, ...]) -> Rearrange:
    """Create einops Rearrange for flattening data.

    Args:
        data_shape: Shape of data.

    Returns:
        Rearrange layer for flattening.
    """
    letters = string.ascii_lowercase[: len(data_shape)]
    data_dim_string = " ".join(letters)
    return Rearrange(
        f"... {data_dim_string} -> ... ({data_dim_string})",
        **dict(zip(letters, data_shape, strict=True)),
    )


def create_normal_diag_plus_lr(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
) -> D.LowRankMultivariateNormal:
    """Create low-rank multivariate normal distribution.

    Args:
        loc: Location parameter.
        cov_factor: Covariance factor matrix.
        cov_diag: Diagonal covariance.
        event_shape: Shape of event space.

    Returns:
        Low-rank multivariate normal distribution.
    """
    return D.LowRankMultivariateNormal(loc, cov_factor, cov_diag)


def create_mixture_normal_diag_plus_lr(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
) -> D.MixtureSameFamily:
    """Create mixture of low-rank multivariate normal distributions.

    Args:
        loc: Location parameter with mixture dimension.
        cov_factor: Covariance factor matrix.
        cov_diag: Diagonal covariance.
        event_shape: Shape of event space.

    Returns:
        Mixture distribution.
    """
    mix = D.Categorical(
        torch.ones(loc.shape[:-1], dtype=torch.float32, device=loc.device)
    )
    comp = D.LowRankMultivariateNormal(loc, cov_factor, cov_diag)
    return D.MixtureSameFamily(mix, comp)


def create_normal_diag(
    loc: torch.Tensor, std: torch.Tensor, *, event_shape: tuple[int, ...]
) -> D.Independent:
    """Create independent normal distribution with diagonal covariance.

    Args:
        loc: Location parameter.
        std: Standard deviation (diagonal).
        event_shape: Shape of event space.

    Returns:
        Independent normal distribution.
    """
    return D.Independent(D.Normal(loc, std), len(event_shape))


def create_mixture_normal_diag(
    loc: torch.Tensor, std: torch.Tensor, *, event_shape: tuple[int, ...]
) -> D.MixtureSameFamily:
    """Create mixture of independent normal distributions.

    Args:
        loc: Location parameter with mixture dimension.
        std: Standard deviation (diagonal).
        event_shape: Shape of event space.

    Returns:
        Mixture distribution.
    """
    mix = D.Categorical(
        torch.ones(loc.shape[:2], dtype=torch.float32, device=loc.device)
    )
    comp = D.Independent(D.Normal(loc, std), len(event_shape))
    dist = D.MixtureSameFamily(mix, comp)
    return dist


def create_normal_fix_diag(
    loc: torch.Tensor, *, event_shape: tuple[int, ...], diag_std: float = 1
) -> D.Independent:
    """Create normal distribution with fixed diagonal covariance.

    Args:
        loc: Location parameter.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation.

    Returns:
        Independent normal distribution.
    """
    std = torch.full_like(loc, diag_std)
    return create_normal_diag(loc, std, event_shape=event_shape)


def create_mixture_normal_fix_diag(
    loc: torch.Tensor, *, event_shape: tuple[int, ...], diag_std: float = 1
) -> D.MixtureSameFamily:
    """Create mixture normal with fixed diagonal covariance.

    Args:
        loc: Location parameter with mixture dimension.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation.

    Returns:
        Mixture distribution.
    """
    std = torch.full_like(loc, diag_std)
    return create_mixture_normal_diag(loc, std, event_shape=event_shape)


def create_normal_ignore_fix_diag(
    loc: torch.Tensor,
    std: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.Independent:
    """Create normal with fixed diagonal, ignoring std parameter.

    Args:
        loc: Location parameter.
        std: Ignored standard deviation parameter.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation to use.

    Returns:
        Independent normal distribution.
    """
    return create_normal_fix_diag(loc, event_shape=event_shape, diag_std=diag_std)


def create_mixture_normal_ignore_fix_diag(
    loc: torch.Tensor,
    std: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.MixtureSameFamily:
    """Create mixture normal with fixed diagonal, ignoring std parameter.

    Args:
        loc: Location parameter with mixture dimension.
        std: Ignored standard deviation parameter.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation to use.

    Returns:
        Mixture distribution.
    """
    return create_mixture_normal_fix_diag(
        loc, event_shape=event_shape, diag_std=diag_std
    )


def create_normal_diag_plus_ignore_lr(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
) -> D.Independent:
    """Create normal with diagonal covariance, ignoring low-rank factor.

    Args:
        loc: Location parameter.
        cov_factor: Ignored covariance factor.
        cov_diag: Diagonal covariance.
        event_shape: Shape of event space.

    Returns:
        Independent normal distribution.
    """
    std = cov_diag.sqrt()
    return create_normal_diag(loc, std, event_shape=event_shape)


def create_mixture_normal_diag_plus_ignore_lr(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
) -> D.MixtureSameFamily:
    """Create mixture normal with diagonal covariance, ignoring low-rank factor.

    Args:
        loc: Location parameter with mixture dimension.
        cov_factor: Ignored covariance factor.
        cov_diag: Diagonal covariance.
        event_shape: Shape of event space.

    Returns:
        Mixture distribution.
    """
    std = cov_diag.sqrt()
    return create_mixture_normal_diag(loc, std, event_shape=event_shape)


def create_normal_ignore_fix_diag_plus_lr(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.Independent:
    """Create normal with fixed diagonal, ignoring cov parameters.

    Args:
        loc: Location parameter.
        cov_factor: Ignored covariance factor.
        cov_diag: Ignored diagonal covariance.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation to use.

    Returns:
        Independent normal distribution.
    """
    return create_normal_fix_diag(loc, event_shape=event_shape, diag_std=diag_std)


def create_mixture_normal_ignore_fix_diag_plus_lr(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.MixtureSameFamily:
    """Create mixture normal with fixed diagonal, ignoring cov parameters.

    Args:
        loc: Location parameter with mixture dimension.
        cov_factor: Ignored covariance factor.
        cov_diag: Ignored diagonal covariance.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation to use.

    Returns:
        Mixture distribution.
    """
    return create_mixture_normal_fix_diag(
        loc, event_shape=event_shape, diag_std=diag_std
    )


def create_normal_lr_plus_fix_diag(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.LowRankMultivariateNormal:
    """Create low-rank normal with fixed diagonal covariance.

    Args:
        loc: Location parameter.
        cov_factor: Covariance factor matrix.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation for diagonal.

    Returns:
        Low-rank multivariate normal distribution.
    """
    cov_diag = torch.full_like(loc, np.square(diag_std))
    return create_normal_diag_plus_lr(
        loc, cov_factor, cov_diag, event_shape=event_shape
    )


def create_mixture_normal_lr_plus_fix_diag(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.MixtureSameFamily:
    """Create mixture low-rank normal with fixed diagonal covariance.

    Args:
        loc: Location parameter with mixture dimension.
        cov_factor: Covariance factor matrix.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation for diagonal.

    Returns:
        Mixture distribution.
    """
    cov_diag = torch.full_like(loc, np.square(diag_std))
    return create_mixture_normal_diag_plus_lr(
        loc, cov_factor, cov_diag, event_shape=event_shape
    )


def create_normal_lr_plus_ignore_fix_diag(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.LowRankMultivariateNormal:
    """Create low-rank normal with fixed diagonal, ignoring cov_diag parameter.

    Args:
        loc: Location parameter.
        cov_factor: Covariance factor matrix.
        cov_diag: Ignored diagonal covariance.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation to use.

    Returns:
        Low-rank multivariate normal distribution.
    """
    return create_normal_lr_plus_fix_diag(
        loc, cov_factor, event_shape=event_shape, diag_std=diag_std
    )


def create_mixture_normal_lr_plus_ignore_fix_diag(
    loc: torch.Tensor,
    cov_factor: torch.Tensor,
    cov_diag: torch.Tensor,
    *,
    event_shape: tuple[int, ...],
    diag_std: float = 1,
) -> D.MixtureSameFamily:
    """Create mixture low-rank normal with fixed diagonal, ignoring cov_diag.

    Args:
        loc: Location parameter with mixture dimension.
        cov_factor: Covariance factor matrix.
        cov_diag: Ignored diagonal covariance.
        event_shape: Shape of event space.
        diag_std: Fixed standard deviation to use.

    Returns:
        Mixture distribution.
    """
    return create_mixture_normal_lr_plus_fix_diag(
        loc, cov_factor, event_shape=event_shape, diag_std=diag_std
    )


@dataclass
class CreateDistributionFunction:
    """Function wrapper for creating distributions from parameters.

    Handles reshaping, parameter transformation, and distribution creation.
    """

    create_distribution_function: Callable[..., D.Distribution]
    create_requires_reshape: bool
    is_multi_mode: bool
    detach_indicators: Sequence[bool]
    mean_position: int = 0
    cov_factor_position: int | None = None
    cov_diag_position: int | None = None
    ignore_last_n: int = 0

    def __post_init__(self) -> None:
        """Validate detach indicators match number of parameters."""
        num_params = (
            1
            + int(self.cov_factor_position is not None)
            + int(self.cov_diag_position is not None)
            + self.ignore_last_n
        )
        assert len(self.detach_indicators) == num_params, (
            f"wrong number of detach indicators {len(self.detach_indicators)} != {num_params}"
            f" for {self.create_distribution_function.__name__}"
        )

    @staticmethod
    def reshape_transform(event_shape: tuple[int, ...]) -> D.ReshapeTransform:
        """Create reshape transform for event shape.

        Args:
            event_shape: Shape of event space.

        Returns:
            Reshape transform.
        """
        return D.ReshapeTransform((np.prod(event_shape, dtype=np.int32),), event_shape)

    @staticmethod
    def reshape_distribution(
        distribution: D.Distribution, event_shape: tuple[int, ...]
    ) -> D.TransformedDistribution:
        """Wrap distribution with reshape transform.

        Args:
            distribution: Base distribution.
            event_shape: Shape of event space.

        Returns:
            Transformed distribution.
        """
        return D.TransformedDistribution(
            distribution,
            [CreateDistributionFunction.reshape_transform(event_shape)],
        )

    def reshape_parameters(
        self,
        *parameters: torch.Tensor,
        data_shape: tuple[int, ...],
    ) -> list[torch.Tensor]:
        """Reshape parameters for distribution creation.

        Args:
            *parameters: Parameter tensors.
            data_shape: Shape of data.

        Returns:
            List of reshaped parameter tensors.
        """
        if self.ignore_last_n > 0:
            parameters = parameters[: -self.ignore_last_n]

        flatten = get_data_flattening(data_shape)

        flat_parameters = [flatten(parameter) for parameter in parameters]

        if self.cov_factor_position is not None:
            flat_parameters[self.cov_factor_position] = rearrange(
                flat_parameters[self.cov_factor_position],
                "... r d -> ... d r",
            )

        return flat_parameters

    def reshape_target(
        self,
        target: torch.Tensor,
        data_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Reshape target for distribution creation.

        Args:
            target: Target tensor.
            data_shape: Shape of data.
        """
        flatten = get_data_flattening(data_shape)
        return flatten(target)

    def __call__(
        self,
        *parameters: torch.Tensor,
        data_shape: tuple[int, ...],
        svd_rotation: bool = False,
        **kwargs: Any,
    ) -> D.Distribution:
        """Create distribution from parameters.

        Args:
            *parameters: Parameter tensors.
            data_shape: Shape of data.
            **kwargs: Additional arguments for distribution creation.

        Returns:
            Created distribution.
        """
        if svd_rotation and self.cov_factor_position is not None:
            parameters = list(parameters)
            parameters[self.cov_factor_position] = shaped_svd_rotation(
                parameters[self.cov_factor_position]
            )

        if self.create_requires_reshape:
            parameters = self.reshape_parameters(*parameters, data_shape=data_shape)

        event_shape = data_shape

        distribution = self.create_distribution_function(
            *parameters, event_shape=event_shape, **kwargs
        )
        if self.create_requires_reshape:
            return self.reshape_distribution(distribution, event_shape)
        else:
            return distribution

    def get_mean(self, parameters: Sequence[torch.Tensor]) -> torch.Tensor:
        """Extract mean from parameters.

        Args:
            parameters: Sequence of parameter tensors.

        Returns:
            Mean tensor.
        """
        if self.is_multi_mode:
            return torch.mean(parameters[self.mean_position], dim=1)
        else:
            return parameters[self.mean_position]

    def get_mode(self, parameters: Sequence[torch.Tensor]) -> torch.Tensor | None:
        """Extract mode from parameters.

        Args:
            parameters: Sequence of parameter tensors.

        Returns:
            Mode tensor or None for multi-mode distributions.
        """
        if self.is_multi_mode:
            return None
        else:
            return parameters[self.mean_position]

    def get_cov_factor(self, parameters: Sequence[torch.Tensor]) -> torch.Tensor | None:
        """Extract covariance factor from parameters.

        Args:
            parameters: Sequence of parameter tensors.

        Returns:
            Covariance factor tensor or None.
        """
        if not self.is_multi_mode and self.cov_factor_position is not None:
            return parameters[self.cov_factor_position]
        else:
            return None

    def get_cov_diag(self, parameters: Sequence[torch.Tensor]) -> torch.Tensor | None:
        """Extract diagonal covariance from parameters.

        Args:
            parameters: Sequence of parameter tensors.

        Returns:
            Diagonal covariance tensor or None.
        """
        if not self.is_multi_mode and self.cov_diag_position is not None:
            return parameters[self.cov_diag_position]
        else:
            return None


create_distribution_dict = {
    "normal_fix_diag": CreateDistributionFunction(
        create_normal_fix_diag,
        False,
        False,
        (False,),
    ),
    "normal_ignore_fix_diag": CreateDistributionFunction(
        create_normal_ignore_fix_diag, False, False, (False, False), cov_diag_position=1
    ),
    "normal_diag": CreateDistributionFunction(
        create_normal_diag, False, False, (False, False), cov_diag_position=1
    ),
    "normal_diag_plus_lr": CreateDistributionFunction(
        create_normal_diag_plus_lr,
        True,
        False,
        (False, False, False),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "normal_diag_plus_ignore_lr": CreateDistributionFunction(
        create_normal_diag_plus_ignore_lr,
        False,
        False,
        (False, True, False),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "normal_lr_plus_ignore_fix_diag": CreateDistributionFunction(
        create_normal_lr_plus_ignore_fix_diag,
        True,
        False,
        (False, False, True),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "normal_ignore_fix_diag_plus_lr": CreateDistributionFunction(
        create_normal_ignore_fix_diag_plus_lr,
        False,
        False,
        (False, True, True),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "normal_lr_plus_fix_diag": CreateDistributionFunction(
        create_normal_lr_plus_fix_diag,
        True,
        False,
        (False, False),
        cov_factor_position=1,
    ),
    "mixture_normal_fix_diag": CreateDistributionFunction(
        create_mixture_normal_fix_diag,
        False,
        True,
        (False,),
    ),
    "mixture_normal_ignore_fix_diag": CreateDistributionFunction(
        create_mixture_normal_ignore_fix_diag,
        False,
        True,
        (False, True),
        cov_diag_position=1,
    ),
    "mixture_normal_diag": CreateDistributionFunction(
        create_mixture_normal_diag, False, True, (False, False), cov_diag_position=1
    ),
    "mixture_normal_diag_plus_lr": CreateDistributionFunction(
        create_mixture_normal_diag_plus_lr,
        True,
        True,
        (False, False, False),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "mixture_normal_diag_plus_ignore_lr": CreateDistributionFunction(
        create_mixture_normal_diag_plus_ignore_lr,
        False,
        True,
        (False, False, False),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "mixture_normal_lr_plus_fix_diag": CreateDistributionFunction(
        create_mixture_normal_lr_plus_fix_diag,
        True,
        True,
        (False, False),
        cov_factor_position=1,
    ),
    "mixture_normal_lr_plus_ignore_fix_diag": CreateDistributionFunction(
        create_mixture_normal_lr_plus_ignore_fix_diag,
        True,
        True,
        (False, False, True),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
    "mixture_normal_ignore_fix_diag_plus_lr": CreateDistributionFunction(
        create_mixture_normal_ignore_fix_diag_plus_lr,
        False,
        True,
        (False, True, True),
        cov_factor_position=1,
        cov_diag_position=2,
    ),
}


create_distribution_dict.update(
    {
        f"{name}_ignore_last_{n}": replace(
            func,
            ignore_last_n=n,
            detach_indicators=func.detach_indicators + (True,) * n,
        )
        for name, func in create_distribution_dict.items()
        for n in range(1, 2)
    }
)
