from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any, Generator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bayesian_torch.layers import (
    Conv1dFlipout,
    Conv1dReparameterization,
    Conv2dFlipout,
    Conv2dReparameterization,
    LinearFlipout,
    LinearReparameterization,
)
from torch.distributions import Independent, Normal, kl_divergence
from torch.nn import init
from torch.nn.parameter import Parameter

from .utils import optional_temporary_attr


class BayesianSamplingWrapper(nn.Module):
    ensemble_size_warning = False

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        self.sampling_modules = [
            m for name, m in net.named_modules() if hasattr(m, "eval_sampling")
        ]

        self.variational_modules = [
            m for name, m in net.named_modules() if hasattr(m, "kl_loss")
        ]

        self.eval_sampling = True

    @staticmethod
    def make_ensemble(
        nets: Iterable[BayesianSamplingWrapper],
    ) -> BayesianSamplingWrapper:
        assert all(isinstance(net, BayesianSamplingWrapper) for net in nets)
        return BayesianSamplingWrapper(nn.ModuleList([net.net for net in nets]))

    @property
    def is_ensemble(self) -> bool:
        return isinstance(self.net, nn.ModuleList)

    def ensemble_size(self) -> int | None:
        if self.is_ensemble:
            return len(self.net)
        else:
            return None

    @property
    def is_variational(self) -> bool:
        return bool(self.variational_modules)

    @property
    def is_bayesian(self) -> bool:
        return bool(self.sampling_modules or self.variational_modules)

    @property
    def eval_sampling(self) -> bool:
        return self._eval_sampling

    @eval_sampling.setter
    def eval_sampling(self, value: bool) -> None:
        self._eval_sampling = value
        for m in self.sampling_modules:
            m.eval_sampling = value

    def kl_loss(self) -> torch.Tensor:
        return sum(m.kl_loss() for m in self.variational_modules)

    def sampling(
        self, value: bool = True
    ) -> Generator[BayesianSamplingWrapper, None, None]:
        return optional_temporary_attr(self, "eval_sampling", value)

    def forward(
        self,
        x: torch.Tensor,
        *args,
        eval_sampling: bool | None = None,
        ensemble_dimension: int = 1,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        with self.sampling(eval_sampling):
            if self.is_ensemble:
                prediction = torch.stack(
                    [net(x, *args, **kwargs) for net in self.net], ensemble_dimension
                )
            else:
                prediction = self.net(x, *args, **kwargs)
        return prediction

    def get_samples(
        self, x: torch.Tensor, n_samples: int = 1, stacking_dimension: int = 1, **kwargs
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if self.is_ensemble:
            samples_remainder = n_samples % len(self.net)
            if samples_remainder != 0:
                if not self.ensemble_size_warning:
                    self.ensemble_size_warning = True
                    print("Warning: n_samples is not divisible by ensemble size.")
                n_samples_per_model = n_samples // len(self.net) + 1
            else:
                n_samples_per_model = n_samples // len(self.net)
        else:
            samples_remainder = 0
            n_samples_per_model = n_samples

        with self.sampling():
            samples = [
                self(x, **kwargs, ensemble_dimension=stacking_dimension)
                for _ in range(n_samples_per_model)
            ]

        if self.is_ensemble:

            def stack_method(samples):
                return torch.stack(samples, stacking_dimension + 1).flatten(
                    stacking_dimension, stacking_dimension + 1
                )

        else:

            def stack_method(samples):
                return torch.stack(samples, stacking_dimension)

        if isinstance(samples[0], torch.Tensor):
            raw_prediction = stack_method(samples)
        else:
            raw_prediction = tuple(
                stack_method(prediction_list)
                for prediction_list in zip(*samples, strict=True)
            )
        if samples_remainder != 0:
            raw_prediction = raw_prediction.moveaxis(stacking_dimension, 0)[
                :n_samples
            ].moveaxis(0, stacking_dimension)

        return raw_prediction


class MeanFieldGaussianConv2d(nn.Conv2d):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_sigma_w: float = 1.0,
        prior_sigma_b: float = 1.0,
        init_sigma_scale: float = 1e-7,
    ) -> None:
        super(MeanFieldGaussianConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )

        self.eval_sampling = True

        # Store prior sigmas, the ELBO needs them
        self.prior_sigma_w = prior_sigma_w
        self.prior_sigma_b = prior_sigma_b

        self.sigma_w = Parameter(
            torch.full_like(self.weight, np.log(init_sigma_scale * prior_sigma_w))
        )

        if self.bias is None:
            self.sigma_b = None
        else:
            self.sigma_b = Parameter(
                torch.full_like(self.bias, np.log(init_sigma_scale * prior_sigma_b))
            )

    @property
    def prior_weight_distribution(self) -> Independent:
        return Independent(
            Normal(
                torch.zeros_like(self.weight),
                torch.full_like(self.weight, self.prior_sigma_w),
            ),
            self.weight.ndim,
        )

    @property
    def prior_bias_distribution(self) -> Independent | None:
        if self.bias is None:
            return None
        return Independent(
            Normal(
                torch.zeros_like(self.bias),
                torch.full_like(self.bias, self.prior_sigma_b),
            ),
            self.bias.ndim,
        )

    @property
    def mean_w(self) -> torch.Tensor:
        return self.weight

    @property
    def mean_b(self) -> torch.Tensor | None:
        return self.bias

    def weight_distribution(self) -> Independent:
        return Independent(
            Normal(
                self.mean_w,
                torch.exp(self.sigma_w),
            ),
            self.mean_w.ndim,
        )

    def bias_distribution(self) -> Independent | None:
        if self.bias is None:
            return None
        return Independent(
            Normal(
                self.mean_b,
                torch.exp(self.sigma_b),
            ),
            self.mean_b.ndim,
        )

    def sampled_weight(self) -> torch.Tensor:
        if self.eval_sampling or self.training:
            sampled_weight = self.weight_distribution().rsample()
        else:
            sampled_weight = self.mean_w
        return sampled_weight

    def sampled_bias(self) -> torch.Tensor | None:
        if self.bias is None:
            return None

        if self.eval_sampling or self.training:
            sampled_bias = self.bias_distribution().rsample()
        else:
            sampled_bias = self.mean_b
        return sampled_bias

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super(MeanFieldGaussianConv2d, self)._conv_forward(
            input, self.sampled_weight(), self.sampled_bias()
        )

    def kl_loss(self) -> torch.Tensor:
        divergence = kl_divergence(
            self.weight_distribution(), self.prior_weight_distribution
        )
        if self.bias is not None:
            divergence += kl_divergence(
                self.bias_distribution(), self.prior_bias_distribution
            )

        return divergence


class MonteCarloDropout2d(nn.Dropout2d):
    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:
        super(MonteCarloDropout2d, self).__init__(p, inplace)
        self.eval_sampling = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.dropout2d(
            input, self.p, self.training or self.eval_sampling, self.inplace
        )


class MonteCarloDropout1d(nn.Dropout1d):
    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:
        super(MonteCarloDropout1d, self).__init__(p, inplace)
        self.eval_sampling = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.dropout1d(
            input, self.p, self.training or self.eval_sampling, self.inplace
        )


class MonteCarloDropout(nn.Dropout):
    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:
        super(MonteCarloDropout, self).__init__(p, inplace)
        self.eval_sampling = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.dropout(
            input, self.p, self.training or self.eval_sampling, self.inplace
        )


def set_dnn_to_bnn_flag(
    module: Callable[..., nn.Module], is_bnn: bool = True
) -> Callable[..., nn.Module]:
    """Wrap a module constructor to tag created instances as BNN-ready."""

    def init(*args: Any, **kwargs: Any) -> nn.Module:
        obj = module(*args, **kwargs)
        obj.dnn_to_bnn_flag = is_bnn
        return obj

    return init


def calculate_kaiming_uniform_bound(
    tensor: torch.Tensor,
    a: float = 0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
) -> float:
    fan = init._calculate_correct_fan(tensor, mode)
    gain = init.calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std  # Calculate uniform bounds from standard deviation
    return bound


class CustomInitReparametrizationBase:
    """Base class for custom initialization of Bayesian layers.

    Subclasses should define properties to specify the attribute names for
    weight/kernel parameters (mu_weight_param and rho_weight_param).
    """

    @property
    def mu_weight_param(self) -> torch.Tensor:
        """Return the mu weight/kernel parameter tensor.

        Subclasses should override this to return self.mu_weight or self.mu_kernel.
        """
        raise NotImplementedError("Subclasses must implement mu_weight_param property")

    @property
    def rho_weight_param(self) -> torch.Tensor:
        """Return the rho weight/kernel parameter tensor.

        Subclasses should override this to return self.rho_weight or self.rho_kernel.
        """
        raise NotImplementedError("Subclasses must implement rho_weight_param property")

    @mu_weight_param.setter
    def mu_weight_param(self, value: torch.Tensor) -> None:
        raise NotImplementedError("Subclasses must implement mu_weight_param setter")

    @rho_weight_param.setter
    def rho_weight_param(self, value: torch.Tensor) -> None:
        raise NotImplementedError("Subclasses must implement rho_weight_param setter")

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(k), 1/sqrt(k)), where k = weight.size(1) * prod(*kernel_size) for conv
        # or k = weight.size(1) for linear
        # For more details see: https://github.com/pytorch/pytorch/issues/15314#issuecomment-477448573
        mu_param = self.mu_weight_param
        init.kaiming_uniform_(mu_param, a=math.sqrt(5))
        mu_bound = calculate_kaiming_uniform_bound(mu_param, a=math.sqrt(5))
        param_std = mu_bound / np.sqrt(3)

        prior_rho_std = self.prior_factor * param_std
        posterior_rho = np.log(np.expm1(self.posterior_init_factor * param_std))

        rho_param = self.rho_weight_param
        rho_param.data.fill_(posterior_rho)
        self.prior_weight_mu.data.fill_(0)
        self.prior_weight_sigma.fill_(prior_rho_std)

        if self.bias:
            fan_in, _ = init._calculate_fan_in_and_fan_out(mu_param)
            if fan_in != 0:
                bound = 1 / math.sqrt(fan_in)
                init.uniform_(self.mu_bias, -bound, bound)

            bias_std = bound / math.sqrt(3)

            posterior_rho_bias = np.log(np.expm1(self.posterior_init_factor * bias_std))
            self.rho_bias.data.fill_(posterior_rho_bias)
            self.prior_bias_mu.data.fill_(0)
            self.prior_bias_sigma.fill_(self.prior_factor * bias_std)


class CustomInitConvReparametrizationBase(CustomInitReparametrizationBase):
    """Base class for custom initialization of convolutional Bayesian layers.

    Uses mu_kernel/rho_kernel naming convention for convolutional layers.
    """

    @property
    def mu_weight_param(self) -> torch.Tensor:
        return self.mu_kernel

    @property
    def rho_weight_param(self) -> torch.Tensor:
        return self.rho_kernel

    @mu_weight_param.setter
    def mu_weight_param(self, value: torch.Tensor) -> None:
        self.mu_kernel.data = value

    @rho_weight_param.setter
    def rho_weight_param(self, value: torch.Tensor) -> None:
        self.rho_kernel.data = value


class CustomInitLinearReparametrizationBase(CustomInitReparametrizationBase):
    """Base class for custom initialization of linear Bayesian layers.

    Uses mu_weight/rho_weight naming convention for linear layers.
    """

    @property
    def mu_weight_param(self) -> torch.Tensor:
        return self.mu_weight

    @property
    def rho_weight_param(self) -> torch.Tensor:
        return self.rho_weight

    @mu_weight_param.setter
    def mu_weight_param(self, value: torch.Tensor) -> None:
        self.mu_weight.data = value

    @rho_weight_param.setter
    def rho_weight_param(self, value: torch.Tensor) -> None:
        self.rho_weight.data = value


class CustomInitConv1dReparameterization(
    CustomInitConvReparametrizationBase, Conv1dReparameterization
):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] | tuple[int],
        stride: int | tuple[int, int] | tuple[int] = 1,
        padding: int | tuple[int, int] | tuple[int] = 0,
        dilation: int | tuple[int, int] | tuple[int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_factor: float = 0.1,
        posterior_init_factor: float | None = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.prior_factor = prior_factor
        self.posterior_init_factor = (
            prior_factor if posterior_init_factor is None else posterior_init_factor
        )

        self.reset_parameters()
        self.dnn_to_bnn_flag = True
        self.eval_sampling = True

    def forward(self, input):
        if self.training or self.eval_sampling:
            return super().forward(input)
        return F.conv1d(
            input,
            self.mu_kernel,
            self.mu_bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class CustomInitConv2dReparameterization(
    CustomInitConvReparametrizationBase, Conv2dReparameterization
):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_factor: float = 0.1,
        posterior_init_factor: float | None = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.prior_factor = prior_factor
        self.posterior_init_factor = (
            prior_factor if posterior_init_factor is None else posterior_init_factor
        )

        self.reset_parameters()
        self.dnn_to_bnn_flag = True
        self.eval_sampling = True

    def forward(self, input):
        if self.training or self.eval_sampling:
            return super().forward(input)
        return F.conv2d(
            input,
            self.mu_kernel,
            self.mu_bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class CustomInitConv1dFlipout(CustomInitConvReparametrizationBase, Conv1dFlipout):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] | tuple[int],
        stride: int | tuple[int, int] | tuple[int] = 1,
        padding: int | tuple[int, int] | tuple[int] = 0,
        dilation: int | tuple[int, int] | tuple[int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_factor: float = 0.1,
        posterior_init_factor: float | None = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.prior_factor = prior_factor
        self.posterior_init_factor = (
            prior_factor if posterior_init_factor is None else posterior_init_factor
        )

        self.reset_parameters()
        self.dnn_to_bnn_flag = True
        self.eval_sampling = True

    def forward(self, input):
        if self.training or self.eval_sampling:
            return super().forward(input)
        return F.conv1d(
            input,
            self.mu_kernel,
            self.mu_bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class CustomInitConv2dFlipout(CustomInitConvReparametrizationBase, Conv2dFlipout):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        prior_factor: float = 0.1,
        posterior_init_factor: float | None = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.prior_factor = prior_factor
        self.posterior_init_factor = (
            prior_factor if posterior_init_factor is None else posterior_init_factor
        )

        self.reset_parameters()
        self.dnn_to_bnn_flag = True
        self.eval_sampling = True

    def forward(self, input):
        if self.training or self.eval_sampling:
            return super().forward(input)
        return F.conv2d(
            input,
            self.mu_kernel,
            self.mu_bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class CustomInitLinearReparameterization(
    CustomInitLinearReparametrizationBase, LinearReparameterization
):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        prior_factor: float = 0.1,
        posterior_init_factor: float | None = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=bias,
        )
        self.prior_factor = prior_factor
        self.posterior_init_factor = (
            prior_factor if posterior_init_factor is None else posterior_init_factor
        )

        self.reset_parameters()
        self.dnn_to_bnn_flag = True
        self.eval_sampling = True

    def forward(self, input):
        if self.training or self.eval_sampling:
            return super().forward(input)
        return F.linear(
            input,
            self.mu_weight,
            self.mu_bias,
        )


class CustomInitLinearFlipout(CustomInitLinearReparametrizationBase, LinearFlipout):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        prior_factor: float = 0.1,
        posterior_init_factor: float | None = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=bias,
        )
        self.prior_factor = prior_factor
        self.posterior_init_factor = (
            prior_factor if posterior_init_factor is None else posterior_init_factor
        )

        self.reset_parameters()
        self.dnn_to_bnn_flag = True
        self.eval_sampling = True

    def forward(self, input):
        if self.training or self.eval_sampling:
            return super().forward(input)
        return F.linear(
            input,
            self.mu_weight,
            self.mu_bias,
        )
