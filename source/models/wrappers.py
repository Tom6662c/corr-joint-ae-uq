from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, unpack

from .. import utils
from ..distribution_training import ParametersetDescription


class DistributionWrapper(nn.Module):
    """Wrapper that converts network outputs to distribution parameters.

    Handles normalization, padding, unpacking predictions, and applying
    naive restoration and projection functions.
    """

    def __init__(
        self,
        net: nn.Module,
        parameter_description: ParametersetDescription | None = None,
        naive_restore_func: Callable[[torch.Tensor], torch.Tensor] | None = None,
        project_func: Callable[[torch.Tensor], torch.Tensor] | None = None,
        pad_base_size: int | None = None,
        input_mean: float | None = None,
        input_std: float | None = None,
    ) -> None:
        """Initialize distribution wrapper.

        Args:
            net: Base neural network.
            parameter_description: Description of parameter set structure.
            naive_restore_func: Function for naive restoration.
            project_func: Function for projecting outputs.
            pad_base_size: Base size for padding calculations.
            input_mean: Mean for input normalization.
            input_std: Standard deviation for input normalization.
        """
        super().__init__()

        self.net = net
        self.parameterset_description = parameter_description
        self.naive_restore_func = naive_restore_func
        self.project_func = project_func
        self.pad_base_size = pad_base_size
        self.input_mean = input_mean
        self.input_std = input_std

    @property
    def last_layer_grad(self) -> torch.Tensor:
        """Get gradient from last layer bias parameters.

        Returns:
            Concatenated bias gradients from last layers.
        """

        def get_bias_grad(layer: nn.Module) -> torch.Tensor:
            bias = getattr(layer, "mu_bias", getattr(layer, "bias", None))
            return bias.grad if bias.grad is not None else torch.zeros_like(bias)

        if hasattr(self.net.net, "last_layers"):
            layers_list = self.net.net.last_layers
        else:
            layers_list = [utils.get_last_layer(self.net.net)]

        grads_list = [get_bias_grad(layer) for layer in layers_list]
        last_layer_bias_grad = torch.cat(grads_list)
        return last_layer_bias_grad

    @staticmethod
    def _get_padding(x: torch.Tensor, base_size: int | None) -> torch.Tensor | None:
        """Calculate padding needed to make spatial dimensions divisible by base_size.

        Args:
            x: Input tensor with shape (B, C, *spatial_dims).
            base_size: Base size for padding calculation.

        Returns:
            Padding tensor or None if no padding needed.
        """
        s = base_size
        _, _, *spatial_dims = x.shape
        if (s is not None) and any(dim % s != 0 for dim in spatial_dims):
            raw_padding = [dim % s for dim in spatial_dims[::-1]]
            padding = torch.tensor(
                [p for r in raw_padding for p in (r // 2, r - r // 2)]
            )
        else:
            padding = None
        return padding

    def forward(
        self,
        x_distorted: torch.Tensor,
        gt: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        denormalize: bool = True,
        return_meta_info: bool = False,
        eval: bool = False,
        eval_samples: int | None = None,
        **kwargs: Any,
    ) -> (
        tuple[torch.Tensor, ...]
        | tuple[
            tuple[torch.Tensor, ...],
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
            int,
            tuple[int, ...],
        ]
    ):
        """Forward pass: predict distribution parameters from distorted input.

        Args:
            x_distorted: Distorted input tensor.
            gt: Optional ground truth tensor.
            mask: Optional mask tensor.
            denormalize: Whether to denormalize outputs.
            return_meta_info: Whether to return metadata.
            eval: Whether in evaluation mode.
            eval_samples: Number of samples for stochastic evaluation.
            **kwargs: Additional arguments passed to network.

        Returns:
            Distribution parameters tuple, or tuple with metadata if return_meta_info=True.
        """
        x_distorted_org = x_distorted

        if isinstance(x_distorted, tuple):
            x_distorted, *other = x_distorted
        else:
            other = None

        if self.input_mean is not None:
            x_distorted = x_distorted - self.input_mean
        if self.input_std is not None:
            x_distorted = x_distorted / self.input_std

        parameterset_description = self.parameterset_description

        padding = self._get_padding(x_distorted, self.pad_base_size)
        if padding is not None:
            # pylint: disable=not-callable
            # pylint: disable=invalid-unary-operand-type
            x_distorted = F.pad(x_distorted, tuple(padding))

        if other is not None:
            x_distorted = x_distorted, *other

        if eval_samples:
            raw_prediction = self.net.get_samples(
                x_distorted, n_samples=eval_samples, **kwargs
            )
            parameterset_description = dataclasses.replace(
                parameterset_description, meta_sampling=True
            )
        else:
            raw_prediction = self.net(x_distorted, eval_sampling=False, **kwargs)

        if padding is not None:
            # pylint: disable=not-callable
            # pylint: disable=invalid-unary-operand-type
            raw_prediction = F.pad(raw_prediction, tuple(-padding))

        (
            parameters,
            masked_gt,
            mask,
            foreground_count,
            total_count,
            event_shape,
        ) = parameterset_description.unpack_prediction(
            raw_prediction,
            gt,
            denormalize=denormalize,
            mask=mask,
        )

        # if self.scale is not None:
        #     x_restored = x_restored * self.scale

        x_restored_raw, *remaining_parameters = parameters

        naive_restored = self.naive_restore_func(x_distorted_org)

        if eval_samples or self.net.is_ensemble:
            x_restored = naive_restored.unsqueeze(1) + torch.vmap(
                self.project_func, 1, 1
            )(x_restored_raw)
        else:
            x_restored = naive_restored + self.project_func(x_restored_raw)
        parameters = x_restored, *remaining_parameters

        if return_meta_info:
            return (
                parameters,
                masked_gt,
                mask,
                foreground_count,
                total_count,
                event_shape,
            )
        else:
            return parameters

    def get_bias_gradient(self) -> dict[str, torch.Tensor]:
        """Get bias gradients organized by parameter name.

        Returns:
            Dictionary mapping parameter names to their bias gradients.
        """
        last_layer_grad = self.last_layer_grad
        rearranged_last_layer_grad = rearrange(
            last_layer_grad, "(a c) -> a c", c=self.parameterset_description.channels
        )
        parameters_grad = unpack(
            rearranged_last_layer_grad,
            self.parameterset_description.packing_list,
            "* c",
        )

        return dict(
            zip(
                self.parameterset_description.parameter_names,
                parameters_grad,
                strict=True,
            )
        )


class SplitModelWrapper(nn.Module):
    """Wrapper for split model architecture with pre-net and main net.

    The pre-net processes the input first, then the main net processes
    the concatenated original input and pre-net output.
    """

    def __init__(
        self,
        net: nn.Module,
        pre_net: nn.Module,
        detach_pre_net: bool = False,
        # pad_base_size=None,
        # pre_pad_base_size=None,
    ) -> None:
        """Initialize split model wrapper.

        Args:
            net: Main network for uncertainty prediction.
            pre_net: Pre-network for initial restoration.
            detach_pre_net: Whether to detach gradients from pre-net output.
        """
        super().__init__()

        self.net = net
        self.pre_net = pre_net
        self.detach_pre_net = detach_pre_net
        # self.n_dirs = n_dirs
        # self.offset = offset
        # self.scale = scale
        # self.project_func = project_func
        # self.pre_pad_base_size = pre_pad_base_size
        # self.pad_base_size = pad_base_size

    @staticmethod
    def _get_padding(x: torch.Tensor, base_size: int | None) -> torch.Tensor | None:
        """Calculate padding for 2D images.

        Args:
            x: Input tensor with shape (B, C, H, W).
            base_size: Base size for padding calculation.

        Returns:
            Padding tensor or None if no padding needed.
        """
        s = base_size
        _, _, height, width = x.shape
        if (s is not None) and ((height % s != 0) or (width % s != 0)):
            pad_h = height % s
            pad_w = width % s
            padding = torch.tensor((pad_h // 2, pad_h // 2, pad_w // 2, pad_w // 2))
        else:
            padding = None
        return padding

    def forward(self, x_distorted: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through split model.

        Args:
            x_distorted: Distorted input tensor.

        Returns:
            Tuple of (restored_image, uncertainty_parameters).
        """

        # x_restored = self.pre_net(x_distorted)
        #
        # if self.offset is not None:
        #     x_distorted = x_distorted - self.offset
        #     x_restored = x_restored - self.offset
        # if self.scale is not None:
        #     x_distorted = x_distorted / self.scale
        #     x_restored = x_restored / self.scale

        ## Pre-process distorted image
        ## ---------------------------
        # if self.pre_net is None:
        #     x = x_distorted
        # else:
        #     padding = self._get_padding(x_distorted, self.pre_pad_base_size)
        #     if padding is not None:
        #         x_distorted = F.pad(x_distorted, tuple(padding))
        #     x_restored = self.pre_net(x_distorted)
        #
        #     if padding is not None:
        #         x = F.pad(
        #             x, tuple(-padding)
        #         )  # pylint: disable=invalid-unary-operand-type

        x_restored = self.pre_net(x_distorted)

        ## Process both images
        ## -------------------
        x = torch.cat((x_distorted, x_restored), dim=1)

        if self.detach_pre_net:
            x = x.detach()

        # padding = self._get_padding(x, self.pad_base_size)
        # if padding is not None:
        #     x = F.pad(x, tuple(padding))

        uncertainty = self.net(x)
        # if self.scale is not None:
        #     w_mat = w_mat * self.scale
        # if padding is not None:
        #     w_mat = F.pad(
        #         w_mat, tuple(-padding)
        #     )  # pylint: disable=invalid-unary-operand-type
        # w_mat = w_mat.unflatten(1, (self.n_dirs, w_mat.shape[1] // self.n_dirs))
        # if self.project_func is not None:
        #     w_mat = w_mat.flatten(0, 1)
        #     w_mat = self.project_func(w_mat)
        #     w_mat = w_mat.unflatten(0, (w_mat.shape[0] // self.n_dirs, self.n_dirs))
        # w_mat = gram_schmidt(w_mat)
        # w_mat = w_mat / w_mat.flatten(3).shape[-1] ** 0.5

        return x_restored, uncertainty

    @property
    def last_layers(self) -> list[nn.Module]:
        """Get last layers from both pre-net and main net.

        Returns:
            List containing last layer from pre-net and main net.
        """
        return [
            utils.get_last_layer(self.pre_net),
            utils.get_last_layer(self.net),
        ]


