from __future__ import annotations

from functools import partial
from collections.abc import Sequence
from typing import Any

import torch.nn as nn

from .. import networks


def get_model(
    in_channels: int,
    out_channels: int | Sequence[int],
    *,
    net_type: str,
    upscale_factor: int,
    mcd: bool,
    vi: bool,
    fo: bool,
    dropout_rate: float,
    prior_factor: float,
    posterior_init_factor: float,
    detach_subnetworks: bool | Sequence[bool] | None = None,
    **kwargs: Any,
) -> nn.Module:
    """Create a neural network model based on configuration.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels (or sequence for multi-head).
        net_type: Type of network ('res_unet', 'res_cnn', 'unet', 'siren', etc.).
        upscale_factor: Upscaling factor for super-resolution.
        mcd: Whether to use Monte Carlo Dropout.
        vi: Whether to use Variational Inference (reparameterization).
        fo: Whether to use Flipout.
        dropout_rate: Dropout probability.
        prior_factor: Prior factor for Bayesian layers.
        posterior_init_factor: Posterior initialization factor.
        detach_subnetworks: Whether to detach subnetworks (for split models).

    Returns:
        Configured neural network module.
    """
    conv2d_layer = nn.Conv2d
    conv1d_layer = nn.Conv1d
    linear_layer = nn.Linear
    dropout2d_layer = nn.Dropout2d
    dropout1d_layer = nn.Dropout1d
    dropout_layer = nn.Dropout
    if mcd:
        dropout2d_layer = networks.MonteCarloDropout2d
        dropout1d_layer = networks.MonteCarloDropout1d
        dropout_layer = networks.MonteCarloDropout
        assert dropout_rate, dropout_rate

    if vi:
        assert not fo
        conv2d_layer = partial(
            networks.CustomInitConv2dReparameterization,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )
        conv1d_layer = partial(
            networks.CustomInitConv1dReparameterization,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )

        linear_layer = partial(
            networks.CustomInitLinearReparameterization,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )

    if fo:
        assert not vi
        conv2d_layer = partial(
            networks.CustomInitConv2dFlipout,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )
        conv1d_layer = partial(
            networks.CustomInitConv1dFlipout,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )
        linear_layer = partial(
            networks.CustomInitLinearFlipout,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )

    if detach_subnetworks:
        assert net_type == "res_unet"

    if net_type == "res_unet":
        ## DDPM for 256x256
        base_net = networks.ResUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            channels_list=(64, 64, 128, 128, 256, 256),
            bottleneck_channels=512,
            downsample_list=(False, True, True, True, True, True),
            attn_list=(False, False, False, False, True, False),
            n_blocks=2,
            n_groups=8,
            attn_heads=1,
            min_channels_decoder=1,
            upscale_factor=upscale_factor,
            conv2d_layer=conv2d_layer,
            conv1d_layer=conv1d_layer,
            dropout2d_layer=dropout2d_layer,
            dropout_rate=dropout_rate,
            detach_subnetworks=detach_subnetworks,
        )

    elif net_type == "res_cnn":
        ## EDSR
        base_net = networks.ResCNN(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=64,
            n_blocks=16,
            upscale_factor=upscale_factor,
            conv2d_layer=conv2d_layer,
            dropout2d_layer=dropout2d_layer,
            dropout_rate=dropout_rate,
        )
    elif "unet" in net_type:
        model_kwargs = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            n_blocks=1,
            n_blocks_bottleneck=2,
            min_channels_decoder=64,
            upscale_factor=upscale_factor,
            conv2d_layer=conv2d_layer,
            dropout2d_layer=dropout2d_layer,
            dropout_rate=dropout_rate,
        )
        if "2" in net_type:
            model_kwargs.update(
                channels_list=(32, 64, 128, 256, 512),
                bottleneck_channels=512,
            )
        else:
            model_kwargs.update(
                channels_list=(32, 64, 128),
                bottleneck_channels=256,
                downsample_list=(False, True, True),
            )
        if "standardized" in net_type:
            cls = networks.UNetStandardized

            if "compatible" in net_type:
                assert upscale_factor == 1
                model_kwargs.update(norm_layer=None, activation_layer=nn.Tanh)
        else:
            cls = networks.UNet

        base_net = cls(**(model_kwargs | kwargs))

    else:
        raise Exception(f'Unsupported net_type: "{net_type}"')

    return base_net
