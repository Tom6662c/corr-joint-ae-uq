from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from functools import partial
from typing import Any, Generator, Literal

import numpy as np
import torch
import torch.nn as nn


class Sequential(nn.Sequential):
    def __init__(self, *args: nn.Module, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def jTmjp(
        self,
        x: torch.Tensor,
        val: torch.Tensor | None,
        matrix: torch.Tensor | None,
        wrt: Literal["input", "weight"] = "input",
        from_diag: bool = False,
        to_diag: bool = False,
        diag_backprop: bool = False,
    ) -> torch.Tensor | list[torch.Tensor] | None:
        """
        jacobian.T matrix jacobian product
        """
        assert (not diag_backprop) or (diag_backprop and to_diag)
        # forward pass
        if val is None:
            val = self.forward(x)
        if matrix is None:
            matrix = torch.ones(
                (val.shape[0], val.shape[1:].numel()),
                device=x.device,
                dtype=x.dtype,
            )
            from_diag = True
        # backward pass
        ms = []

        for k in range(len(self._modules_list) - 1, -1, -1):
            # backpropagate through the weight
            if wrt == "weight":
                m_k = self._modules_list[k].jTmjp(
                    self.feature_maps[k],
                    self.feature_maps[k + 1],
                    matrix,
                    wrt="weight",
                    from_diag=(
                        from_diag if k == len(self._modules_list) - 1 else diag_backprop
                    ),
                    to_diag=to_diag,
                    diag_backprop=diag_backprop,
                )
                if m_k is not None:
                    # ms = m_k + ms if isinstance(m_k, list) else [m_k] + ms
                    ms = [m_k] + ms
                if k == 0:
                    break
            # backpropagate through the input
            matrix = self._modules_list[k].jTmjp(
                self.feature_maps[k],
                self.feature_maps[k + 1],
                matrix,
                wrt="input",
                from_diag=(
                    from_diag if k == len(self._modules_list) - 1 else diag_backprop
                ),
                to_diag=(to_diag if k == 0 else diag_backprop),
                diag_backprop=diag_backprop,
            )
        if wrt == "input":
            return matrix
        elif wrt == "weight":
            if len(ms) == 0:  # case of a Sequential with no parametric layers inside
                return None
            if to_diag:  # diagonal case returns the tensor of the diagonal
                return torch.cat(ms, dim=1)
            else:  # non diagonal case returns a list of tensor, one for each layer
                return ms


class SelectChannels(nn.Module):
    """Utility layer to slice channel dimensions of a tensor."""

    def __init__(self, channels: int | slice | Sequence[int]):
        super().__init__()
        if isinstance(channels, int):
            channels = slice(channels)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input tensor restricted to the configured channels."""
        return x[:, self.channels]


@contextmanager
def temporary_attr(
    net: nn.Module, attr: str, value: Any
) -> Generator[nn.Module, None, None]:
    """Temporarily switch an attribute on a module inside a context."""
    prev_attr = getattr(net, attr)
    try:
        setattr(net, attr, value)
        yield net
    finally:
        setattr(net, attr, prev_attr)


@contextmanager
def optional_temporary_attr(
    net: nn.Module, attr: str, value: Any
) -> Generator[nn.Module, None, None]:
    """Temporarily set an attribute when a non-None value is provided."""
    prev_attr = getattr(net, attr)
    try:
        if value is not None:
            setattr(net, attr, value)
        yield net
    finally:
        setattr(net, attr, prev_attr)


def factor_weights(
    module: nn.Module, factor: float | None = None, bias_factor: float | None = None
) -> nn.Module:
    """Scale weights, bias, and Bayesian priors by a multiplicative factor."""

    def _scale_rho_inplace(param: nn.Parameter, scale: float) -> None:
        # Keep the same Parameter object so optimizers keep their state.
        sigma = torch.log1p(torch.exp(param))
        param.copy_(torch.log(torch.expm1(scale * sigma)))

    with torch.no_grad():
        if factor is not None:
            if bias_factor is None:
                bias_factor = factor
            if hasattr(module, "weight"):
                module.weight *= factor
            if (
                hasattr(module, "bias")
                and not isinstance(module.bias, bool)
                and (module.bias is not None)
            ):
                module.bias *= bias_factor
            if hasattr(module, "prior_sigma_w"):
                module.prior_sigma_w *= factor
            if hasattr(module, "prior_sigma_b") and (module.prior_sigma_b is not None):
                module.prior_sigma_b *= bias_factor

            if hasattr(module, "prior_variance"):
                module.prior_variance *= factor
            if hasattr(module, "prior_weight_sigma"):
                module.prior_weight_sigma *= factor
            if hasattr(module, "prior_weight_mu"):
                module.prior_weight_mu *= factor

            if hasattr(module, "prior_bias_sigma"):
                module.prior_bias_sigma *= bias_factor
            if hasattr(module, "prior_bias_mu") and (module.prior_bias_mu is not None):
                module.prior_bias_mu *= bias_factor

            if hasattr(module, "mu_kernel"):
                module.mu_kernel *= factor
            if hasattr(module, "mu_weight"):
                module.mu_weight *= factor
            if hasattr(module, "mu_bias") and (module.mu_bias is not None):
                module.mu_bias *= bias_factor

            if hasattr(module, "rho_kernel"):
                _scale_rho_inplace(module.rho_kernel, factor)
            if hasattr(module, "rho_weight"):
                _scale_rho_inplace(module.rho_weight, factor)
            if hasattr(module, "rho_bias") and (module.rho_bias is not None):
                _scale_rho_inplace(module.rho_bias, bias_factor)
    return module


class SkipConnection(nn.Module):
    def __init__(self, *args: nn.Module) -> None:
        super().__init__()

        self._F = nn.Sequential(*args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self._F(x)], dim=1)


class ShortcutBlock(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        shortcut: nn.Module | None = None,
        factor: float | None = None,
    ) -> None:
        super().__init__()

        self.base = base
        self.shortcut = shortcut
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.base(x)
        if self.shortcut is not None:
            shortcut = self.shortcut(shortcut)
        if self.factor is not None:
            x = x * self.factor
        x = x + shortcut
        return x


class ResBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        n_groups: int = 8,
        dropout_rate: float = 0.0,
        conv2d_layer: Callable[..., nn.Conv2d] = nn.Conv2d,
        dropout2d_layer: Callable[..., nn.Dropout2d] = nn.Dropout2d,
    ) -> None:
        super().__init__()

        layers = [
            conv2d_layer(dim, dim_out, 3, padding=1),
            nn.GroupNorm(n_groups, dim_out),
            nn.SiLU(),
            conv2d_layer(dim_out, dim_out, 3, padding=1),
            nn.GroupNorm(n_groups, dim_out),
            nn.SiLU(),
        ]
        if dropout_rate > 0:
            layers.append(dropout2d_layer(dropout_rate))

        self.block = ShortcutBlock(
            nn.Sequential(*layers),
            shortcut=conv2d_layer(dim, dim_out, 1) if dim != dim_out else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Attention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        attention_channels: int | None = None,
        heads: int = 4,
        conv1d_layer: Callable[..., nn.Conv1d] = nn.Conv1d,
    ) -> None:
        super().__init__()
        self.heads = heads

        if attention_channels is None:
            attention_channels = in_channels

        self.conv_in = conv1d_layer(in_channels, 3 * attention_channels, 1, bias=False)
        self.conv_out = factor_weights(
            conv1d_layer(attention_channels, in_channels, 1), factor=1e-6
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        shape = x.shape
        x = x.flatten(2)

        x = self.conv_in(x)
        x = x.unflatten(1, (3, self.heads, -1))
        q, k, v = x[:, 0], x[:, 1], x[:, 2]

        attn = torch.einsum(f"bhki,bhka->bhia", q, k)
        attn = attn * attn.shape[1] ** -0.5
        attn = attn.softmax(dim=-1)
        x = torch.einsum(f"bhia,bhda->bhdi", attn, v)

        x = x.flatten(1, 2)
        x = self.conv_out(x)

        x = x.unflatten(2, shape[2:])
        x = x + x_in
        return x
