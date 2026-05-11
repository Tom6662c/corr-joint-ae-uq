from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
import torch
import torch.nn as nn

from .. import utils
from .utils import Attention, ResBlock, ShortcutBlock, SkipConnection, factor_weights


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int | None = None,
        channels_list: Sequence[int] = (32, 64, 128, 256),
        bottleneck_channels: int = 512,
        downsample_list: Sequence[bool] = (False, True, True, True),
        n_blocks: int = 2,
        n_blocks_bottleneck: int = 2,
        min_channels_decoder: int = 64,
        upscale_factor: int = 1,
        output_factor: float | None = None,
        n_groups: int = 8,
        dropout_rate: float = 0.0,
        conv2d_layer: Callable[..., nn.Conv2d] = nn.Conv2d,
        dropout2d_layer: Callable[..., nn.Dropout2d] = nn.Dropout2d,
    ) -> None:

        super().__init__()
        self.max_scale_factor = 2 ** np.sum(downsample_list)

        if out_channels is None:
            out_channels = in_channels

        ch = in_channels

        ## Encoder
        ## =======
        self.encoder_blocks = nn.ModuleList([])
        ch_hidden_list = []

        layers = []
        ch_ = channels_list[0]
        layers.append(conv2d_layer(ch, ch_, 3, padding=1))
        ch = ch_
        self.encoder_blocks.append(nn.Sequential(*layers))
        ch_hidden_list.append(ch)

        for i_level in range(len(channels_list)):
            ch_ = channels_list[i_level]
            downsample = downsample_list[i_level]

            layers = []
            if downsample:
                layers.append(nn.MaxPool2d(2))
            for _ in range(n_blocks):
                layers.append(conv2d_layer(ch, ch_, 3, padding=1))
                ch = ch_
                layers.append(nn.GroupNorm(n_groups, ch))
                layers.append(nn.LeakyReLU(0.1))
                if dropout_rate > 0:
                    layers.append(dropout2d_layer(dropout_rate))
            self.encoder_blocks.append(nn.Sequential(*layers))
            ch_hidden_list.append(ch)

        ## Bottleneck
        ## ==========
        ch_ = bottleneck_channels
        layers = []
        for _ in range(n_blocks_bottleneck):
            layers.append(conv2d_layer(ch, ch_, 3, padding=1))
            ch = ch_
            layers.append(nn.GroupNorm(n_groups, ch))
            layers.append(nn.LeakyReLU(0.1))
            if dropout_rate > 0:
                layers.append(dropout2d_layer(dropout_rate))
        self.bottleneck = nn.Sequential(*layers)

        ## Decoder
        ## =======
        self.decoder_blocks = nn.ModuleList([])
        for i_level in reversed(range(len(channels_list))):
            ch_ = max(channels_list[i_level], min_channels_decoder)
            downsample = downsample_list[i_level]
            ch = ch + ch_hidden_list.pop()
            layers = []

            for _ in range(n_blocks):
                layers.append(conv2d_layer(ch, ch_, 3, padding=1))
                ch = ch_
                layers.append(nn.GroupNorm(n_groups, ch))
                layers.append(nn.LeakyReLU(0.1))
                if dropout_rate > 0:
                    layers.append(dropout2d_layer(dropout_rate))
            if downsample:
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.decoder_blocks.append(nn.Sequential(*layers))

        ch = ch + ch_hidden_list.pop()
        ch_ = max(channels_list[0], min_channels_decoder)
        layers = []
        if upscale_factor != 1:
            factors = (2,) * int(np.log2(upscale_factor))
            assert (
                np.prod(factors) == upscale_factor
            ), "Upscale factor must be a power of 2"
            for f in factors:
                layers.append(conv2d_layer(ch, ch_ * f**2, kernel_size=3, padding=1))
                layers.append(nn.PixelShuffle(f))
                ch = ch_
        layers.append(
            factor_weights(conv2d_layer(ch, out_channels, 1), factor=output_factor)
        )
        self.decoder_blocks.append(nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = []
        for block in self.encoder_blocks:
            x = block(x)
            h.append(x)

        x = self.bottleneck(x)
        for block in self.decoder_blocks:
            x = torch.cat((x, h.pop()), dim=1)
            x = block(x)

        return x


def UNetStandardized(
    in_channels: int = 3,
    out_channels: int | Sequence[int] | None = None,
    channels_list: Sequence[int] = (32, 64, 128, 256),
    bottleneck_channels: int = 512,
    downsample_list: Sequence[bool] = (False, True, True, True),
    n_blocks: int = 2,
    n_blocks_bottleneck: int = 2,
    min_channels_decoder: int = 64,
    upscale_factor: int = 1,
    output_factor: float | None = None,
    dropout_rate: float = 0.0,
    conv2d_layer: Callable[..., nn.Conv2d] = nn.Conv2d,
    dropout2d_layer: Callable[..., nn.Dropout2d] = nn.Dropout2d,
    sequential_layer: Callable[..., nn.Sequential] = nn.Sequential,
    skip_connection_layer: Callable[..., nn.Module] = SkipConnection,
    max_pool_layer: Callable[..., nn.Module] = nn.MaxPool2d,
    upsample_layer: Callable[..., nn.Module] = partial(nn.Upsample, mode="nearest"),
    # norm_layer=None,  # partial(nn.GroupNorm, n_groups),
    # activation_layer=nn.Tanh,  # partial(nn.LeakyReLU, 0.1),
    norm_layer: Callable[..., nn.Module] | None = partial(nn.GroupNorm, 8),
    activation_layer: Callable[..., nn.Module] = partial(nn.LeakyReLU, 0.1),
    pixel_shuffel_layer: Callable[..., nn.Module] = nn.PixelShuffle,
) -> nn.Module:

    if out_channels is None:
        out_channels = in_channels

    ch = in_channels

    encoder_channel_list = np.array(
        [channels_list[0], *channels_list, bottleneck_channels]
    )
    output_decoder_channel_list = np.maximum(min_channels_decoder, channels_list)
    input_decoder_channel_list = (
        np.concatenate((output_decoder_channel_list, [encoder_channel_list[-1]]))
        + encoder_channel_list[:-1]
    )

    ## Bottleneck
    ## ==========
    ch_ = bottleneck_channels
    ch = channels_list[-1]
    layers = []
    for _ in range(n_blocks_bottleneck):
        layers.append(conv2d_layer(ch, ch_, 3, padding=1))
        ch = ch_
        if norm_layer is not None:
            layers.append(norm_layer(ch))
        layers.append(activation_layer())
        if dropout_rate > 0:
            layers.append(dropout2d_layer(dropout_rate))

    # skip blocks
    for i_level in reversed(range(len(channels_list))):

        skip_layer = skip_connection_layer(*layers)

        ch = encoder_channel_list[i_level]
        ch_ = encoder_channel_list[i_level + 1]
        downsample = downsample_list[i_level]

        layers = []
        if downsample:
            layers.append(max_pool_layer(2))
        for _ in range(n_blocks):
            layers.append(conv2d_layer(ch, ch_, 3, padding=1))
            ch = ch_
            if norm_layer is not None:
                layers.append(norm_layer(ch))
            layers.append(activation_layer())
            if dropout_rate > 0:
                layers.append(dropout2d_layer(dropout_rate))

        encoder_block = sequential_layer(*layers)

        layers = []
        ch = output_decoder_channel_list[i_level]
        ch = input_decoder_channel_list[i_level + 1]
        downsample = downsample_list[i_level]

        for _ in range(n_blocks):
            layers.append(conv2d_layer(ch, ch_, 3, padding=1))
            ch = ch_
            if norm_layer is not None:
                layers.append(norm_layer(ch))
            layers.append(activation_layer())
            if dropout_rate > 0:
                layers.append(dropout2d_layer(dropout_rate))
        if downsample:
            layers.append(upsample_layer(scale_factor=2))

        decoder_block = sequential_layer(*layers)

        layers = encoder_block, skip_layer, decoder_block

    skip_layer = sequential_layer(*layers)
    # outermost layers
    layers = []
    layers.append(conv2d_layer(in_channels, channels_list[0], 3, padding=1))
    encoder_block = sequential_layer(*layers)

    ch = channels_list[0]
    ch_ = max(channels_list[0], min_channels_decoder)
    layers = []
    if upscale_factor != 1:
        factors = (2,) * int(np.log2(upscale_factor))
        assert np.prod(factors) == upscale_factor, "Upscale factor must be a power of 2"
        for f in factors:
            layers.append(conv2d_layer(ch, ch_ * f**2, kernel_size=3, padding=1))
            layers.append(pixel_shuffel_layer(f))
            ch = ch_
    layers.append(
        factor_weights(conv2d_layer(ch, out_channels, 1), factor=output_factor)
    )
    decoder_block = sequential_layer(*layers)

    model = sequential_layer(encoder_block, skip_layer, decoder_block)

    model.max_scale_factor = 2 ** np.sum(downsample_list)
    return model


class ResUNet(nn.Module):

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int | Sequence[int] | None = None,
        channels_list: Sequence[int] = (128, 128, 256, 256, 512, 512),
        bottleneck_channels: int = 512,
        downsample_list: Sequence[bool] = (False, True, True, True, True, True),
        attn_list: Sequence[bool] = (False, False, False, False, True, False),
        n_blocks: int = 2,
        min_channels_decoder: int = 1,
        upscale_factor: int = 1,
        output_factor: float | None = None,
        n_groups: int = 8,
        attn_heads: int = 1,
        split_decoder_blocks: int = 1,
        detach_subnetworks: Sequence[bool] | bool = False,
        dropout_rate: float = 0.0,
        conv1d_layer: Callable[..., nn.Conv1d] = nn.Conv1d,
        conv2d_layer: Callable[..., nn.Conv2d] = nn.Conv2d,
        dropout2d_layer: Callable[..., nn.Dropout2d] = nn.Dropout2d,
    ) -> None:

        super().__init__()
        self.max_scale_factor = 2 ** np.sum(downsample_list)

        if out_channels is None:
            out_channels = in_channels
        if isinstance(out_channels, (tuple, list)):
            out_channels_list = out_channels
        else:
            out_channels_list = [out_channels]
            split_decoder_blocks = 0

        self.detach_subnetworks = detach_subnetworks
        ch = in_channels

        ## Encoder
        ## =======
        self.encoder_blocks = nn.ModuleList([])
        ch_hidden_list = []

        layers = []
        ch_ = channels_list[0]
        layers.append(conv2d_layer(ch, ch_, 3, padding=1))
        ch = ch_
        self.encoder_blocks.append(nn.Sequential(*layers))
        ch_hidden_list.append(ch)

        for i_level in range(len(channels_list)):
            ch_ = channels_list[i_level]
            downsample = downsample_list[i_level]
            attn = attn_list[i_level]

            if downsample:
                layers = []
                layers.append(conv2d_layer(ch, ch, 3, padding=1, stride=2))
                self.encoder_blocks.append(nn.Sequential(*layers))
                ch_hidden_list.append(ch)

            for _ in range(n_blocks):
                layers = []
                layers.append(
                    ResBlock(
                        ch,
                        ch_,
                        n_groups=n_groups,
                        dropout_rate=dropout_rate,
                        conv2d_layer=conv2d_layer,
                        dropout2d_layer=dropout2d_layer,
                    )
                )
                ch = ch_
                if attn:
                    layers.append(
                        Attention(ch, heads=attn_heads, conv1d_layer=conv1d_layer)
                    )
                self.encoder_blocks.append(nn.Sequential(*layers))
                ch_hidden_list.append(ch)

        ## Bottleneck
        ## ==========
        ch_ = bottleneck_channels
        layers = []
        layers.append(
            ResBlock(
                ch,
                ch_,
                n_groups=n_groups,
                dropout_rate=dropout_rate,
                conv2d_layer=conv2d_layer,
            )
        )
        ch = ch_
        layers.append(Attention(ch, heads=attn_heads, conv1d_layer=conv1d_layer))
        layers.append(
            ResBlock(
                ch,
                ch,
                n_groups=n_groups,
                dropout_rate=dropout_rate,
                conv2d_layer=conv2d_layer,
            )
        )
        self.bottleneck = nn.Sequential(*layers)

        ## Decoder
        ## =======
        self.decoder_blocks = nn.ModuleList([])
        for i_level in reversed(range(len(channels_list))):
            ch_ = max(channels_list[i_level], min_channels_decoder)
            downsample = downsample_list[i_level]
            attn = attn_list[i_level]

            if i_level < split_decoder_blocks - 1:
                n_parallel_blocks = len(out_channels)
            else:
                n_parallel_blocks = 1

            parallel_decoder_blocks = []

            for _ in range(n_blocks):
                ch_in = ch + ch_hidden_list.pop()
                for i in range(n_parallel_blocks):
                    layers = []
                    layers.append(
                        ResBlock(
                            ch_in,
                            ch_,
                            n_groups=n_groups,
                            dropout_rate=dropout_rate,
                            conv2d_layer=conv2d_layer,
                        )
                    )
                    if attn:
                        layers.append(
                            Attention(ch_, heads=attn_heads, conv1d_layer=conv1d_layer)
                        )
                    decoder_block = nn.Sequential(*layers)
                    parallel_decoder_blocks.append(decoder_block)
                if n_parallel_blocks > 1:
                    decoder_block = nn.ModuleList(parallel_decoder_blocks)
                self.decoder_blocks.append(decoder_block)
                ch = ch_

            if downsample:
                parallel_decoder_blocks = []
                ch_hidden = ch_hidden_list.pop()

                for i in range(n_parallel_blocks):

                    layers = []
                    layers.append(
                        ResBlock(
                            ch + ch_hidden,
                            ch,
                            n_groups=n_groups,
                            dropout_rate=dropout_rate,
                            conv2d_layer=conv2d_layer,
                        )
                    )
                    if attn:
                        layers.append(
                            Attention(ch, heads=attn_heads, conv1d_layer=conv1d_layer)
                        )
                    layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    layers.append(conv2d_layer(ch, ch, 3, padding=1))

                    decoder_block = nn.Sequential(*layers)
                    parallel_decoder_blocks.append(decoder_block)

                if n_parallel_blocks > 1:
                    decoder_block = nn.ModuleList(parallel_decoder_blocks)
                self.decoder_blocks.append(decoder_block)

        parallel_decoder_blocks = []
        ch_ = max(channels_list[0], min_channels_decoder)
        ch = ch + ch_hidden_list.pop()
        for i, out_channels in enumerate(out_channels_list):

            layers = []
            layers.append(
                ResBlock(
                    ch,
                    ch_,
                    n_groups=n_groups,
                    dropout_rate=dropout_rate,
                    conv2d_layer=conv2d_layer,
                )
            )
            layers.append(nn.GroupNorm(n_groups, ch_))
            layers.append(nn.SiLU())
            if upscale_factor != 1:
                factors = (2,) * int(np.log2(upscale_factor))
                assert (
                    np.prod(factors) == upscale_factor
                ), "Upscale factor must be a power of 2"
                for f in factors:
                    layers.append(
                        conv2d_layer(ch_, ch_ * f**2, kernel_size=3, padding=1)
                    )
                    layers.append(nn.PixelShuffle(f))
            layers.append(
                factor_weights(conv2d_layer(ch_, out_channels, 1), factor=output_factor)
            )
            decoder_block = nn.Sequential(*layers)
            parallel_decoder_blocks.append(decoder_block)

        if len(out_channels_list) > 1:
            decoder_block = nn.ModuleList(parallel_decoder_blocks)

        self.decoder_blocks.append(decoder_block)

    @property
    def last_layers(self) -> list[nn.Module]:
        last_blocks = self.decoder_blocks[-1]
        if not isinstance(last_blocks, nn.ModuleList):
            last_blocks = [last_blocks]

        return [utils.get_last_layer(block) for block in last_blocks]

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        h = []
        for block in self.encoder_blocks:
            x = block(x)
            h.append(x)

        parallel = False

        x = self.bottleneck(x)
        for block in self.decoder_blocks:
            skip = h.pop()

            if isinstance(block, nn.ModuleList):
                if not parallel:
                    parallel = True
                    x = [x] * len(block)

                new_x = []

                for parallel_x, parallel_block, detach in zip(
                    x, block, self.detach_subnetworks
                ):
                    if detach:
                        parallel_x = parallel_x.detach()
                        parallel_skip = skip.detach()
                    else:
                        parallel_skip = skip

                    parallel_x = torch.cat((parallel_x, parallel_skip), dim=1)

                    new_x.append(parallel_block(parallel_x))

                x = tuple(new_x)
            else:
                x = torch.cat((x, skip), dim=1)
                x = block(x)

        return x


class ResCNN(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        hidden_channels: int = 64,
        n_blocks: int = 16,
        upscale_factor: int = 1,
        output_factor: float | None = None,
        dropout_rate: float = 0.0,
        conv2d_layer: Callable[..., nn.Conv2d] = nn.Conv2d,
        dropout2d_layer: Callable[..., nn.Dropout2d] = nn.Dropout2d,
    ) -> None:

        super().__init__()
        self.max_scale_factor = 1

        if out_channels is None:
            out_channels = in_channels

        ch = in_channels
        layers = []

        ## Input block
        ## ===========
        layers.append(conv2d_layer(ch, hidden_channels, 3, padding=1))
        ch = hidden_channels

        ## Main block
        ## ==========
        main_layers = []
        for _ in range(n_blocks):

            inner_layers = [
                conv2d_layer(ch, ch, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ]
            if dropout_rate > 0:
                inner_layers.append(dropout2d_layer(dropout_rate))

            inner_layers.append(conv2d_layer(ch, ch, kernel_size=3, padding=1))

            layers.append(ShortcutBlock(nn.Sequential(*inner_layers)))
        layers.append(conv2d_layer(ch, ch, 3, padding=1))
        layers += [ShortcutBlock(nn.Sequential(*main_layers))]

        ## Output block
        ## ============
        if upscale_factor != 1:
            factors = (2,) * int(np.log2(upscale_factor))
            assert (
                np.prod(factors) == upscale_factor
            ), "Upscale factor must be a power of 2"
            for f in factors:
                layers.append(conv2d_layer(ch, ch * f**2, kernel_size=3, padding=1))
                layers.append(nn.PixelShuffle(f))
        layers.append(
            factor_weights(
                conv2d_layer(ch, out_channels, kernel_size=3, padding=1),
                factor=output_factor,
            )
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return x
