from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import subprocess
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
import einops


def sample_to_width(
    x: torch.Tensor, width: int = 1580, padding_size: int = 2
) -> torch.Tensor:
    """Sample images to fit within specified width.

    Samples a subset of images from a batch to fit within a target width
    when displayed in a grid.

    Args:
        x: Input tensor with shape (..., n_samples, ..., sample_width).
        width: Target width in pixels.
        padding_size: Padding size between samples in pixels.

    Returns:
        Tensor with sampled images along the n_samples dimension.
    """
    *_, n_samples_raw, _, _, sample_width = x.shape
    n_samples = min(
        (width - padding_size) // (sample_width + padding_size), n_samples_raw
    )
    indices = torch.linspace(
        0, n_samples_raw - 1, n_samples, dtype=int, device=x.device
    )
    return x.index_select(-4, indices)


def imgs_to_grid(
    imgs: torch.Tensor, nrows: int | None = None, **make_grid_args: Any
) -> torch.Tensor:
    """Convert images to grid layout.

    Arranges images in a grid using torchvision.utils.make_grid. Handles
    5D tensors (batch, nested, channels, height, width) by flattening.

    Args:
        imgs: Image tensor with shape (N, C, H, W) or (B, N, C, H, W).
        nrows: Number of rows in grid. If None, computed from square root.
        **make_grid_args: Additional arguments passed to make_grid.

    Returns:
        Grid image tensor with shape (C, grid_H, grid_W).
    """
    imgs = imgs.detach().cpu()
    if imgs.ndim == 5:
        nrow = imgs.shape[1]
        imgs = einops.rearrange(imgs, "b n c h w -> (b n) c h w")
    elif nrows is None:
        nrow = int(np.ceil(np.sqrt(len(imgs))))

    make_grid_args2 = dict(value_range=(0, 1), pad_value=1.0)
    make_grid_args2.update(make_grid_args)
    img = torchvision.utils.make_grid(imgs, nrow=nrow, **make_grid_args2).clamp(0, 1)
    return img


def create_lookup_table_torch(N, seg, gamma=1.0, device=None, dtype=torch.float32):
    """
    PyTorch version of matplotlib's _create_lookup_table for one channel.
    seg: sequence of (x, y0, y1), x in [0,1], increasing.
    """
    device = device or torch.device("cpu")
    x = torch.linspace(0.0, 1.0, N, device=device, dtype=dtype)

    if gamma != 1.0:
        x = x**gamma

    xp, y0, *optional_y1 = (
        torch.tensor(x, device=device, dtype=dtype) for x in zip(*seg, strict=True)
    )
    if len(optional_y1) == 0:
        y1 = y0
    else:
        (y1,) = optional_y1
    # seg = torch.tensor(seg, device=device, dtype=dtype)  # (K, 3)
    # xp = seg[:, 0]
    # y0 = seg[:, 1]
    # y1 = seg[:, 2]

    lut = x.new_empty((N, *y0.shape[1:]))
    view = (-1,) + ((1,) * (y0.ndim - 1))

    # Below first breakpoint and above last: clamp
    lut[x <= xp[0]] = y0[0]
    lut[x >= xp[-1]] = y1[-1]

    # Piecewise linear between breakpoints
    for i in range(len(xp) - 1):
        x_start = xp[i]
        x_end = xp[i + 1]
        mask = (x > x_start) & (x < x_end)
        if not mask.any():
            continue
        t = ((x[mask] - x_start) / (x_end - x_start)).view(view)
        lut[mask] = y1[i] + t * (y0[i + 1] - y1[i])

    return lut


def create_multichannel_lookup_table_torch(
    N: int,
    segs: list[tuple[float, float, float]],
    gamma: float = 1.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
):
    return torch.stack(
        [create_lookup_table_torch(N, seg, gamma, device, dtype) for seg in segs],
        dim=-1,
    )


BWR_DATA = (
    (0.00, (0, 0, 1)),
    (0.5, (1, 1, 1)),
    (1.00, (1, 0, 0)),
)

JET_DATA = [
    (
        (0.00, 0),
        (0.35, 0),
        (0.66, 1),
        (0.89, 1),
        (1.00, 0.5),
    ),
    (
        (0.000, 0),
        (0.125, 0),
        (0.375, 1),
        (0.640, 1),
        (0.910, 0),
        (1.000, 0),
    ),
    (
        (0.00, 0.5),
        (0.11, 1),
        (0.34, 1),
        (0.65, 0),
        (1.00, 0),
    ),
]

JET_LUT = create_multichannel_lookup_table_torch(256, JET_DATA)
BWR_LUT = create_lookup_table_torch(256, BWR_DATA)


def apply_colormap(
    img: torch.Tensor,
    vmin: float | None = 0,
    vmax: float | None = 1,
    lut: torch.Tensor = JET_LUT,
):
    """
    Apply a jet-like LinearSegmentedColormap to a scalar tensor.

    img: (...,) tensor of scalars
    returns: (..., 3) tensor with values in [0,1] (R,G,B)
    """
    dtype = img.dtype if img.is_floating_point() else torch.float32

    if vmin is None:
        vmin = float(img.min())
    if vmax is None:
        vmax = float(img.max())
    if vmax <= vmin:
        raise ValueError("vmax must be > vmin")

    # Normalize to [0,1]
    x = (img.to(dtype) - vmin) / (vmax - vmin)
    x = x.clamp(0.0, 1.0)
    N = len(lut)
    idx = (x * (N - 1)).round().long().clamp(0, N - 1)

    return lut.to(dtype=dtype, device=img.device)[idx]


def scale_img_centered(x: torch.Tensor, quantile: float | None = None) -> torch.Tensor:
    """Scale image tensor to [-1, 1] range.

    Scales tensor values to [-1, 1] by dividing by maximum absolute value.
    """

    if quantile is None:
        return x / torch.abs(x).flatten(-3).max(-1).values[..., None, None, None]
    else:
        return (
            x / torch.abs(x).flatten(-3).quantile(quantile)[..., None, None, None]
        ).clamp(-1, 1)


def centered_to_positive(x: torch.Tensor) -> torch.Tensor:
    """Center image to 0.5.

    Scales tensor values to [0, 1] by dividing by maximum absolute value
    and shifting to center at 0.5.
    """
    return x / 2 + 0.5


def scale_img(x: torch.Tensor) -> torch.Tensor:
    """Scale image tensor to [0, 1] range.

    Scales tensor values to [0, 1] by dividing by maximum absolute value
    and shifting to center at 0.5.

    Args:
        x: Input tensor with at least 3 spatial dimensions.

    Returns:
        Scaled tensor with values in [0, 1] range.
    """
    return centered_to_positive(scale_img_centered(x))


def scale_img_positive(x: torch.Tensor, quantile: float | None = None) -> torch.Tensor:
    """Scale image tensor to [0, 1] range.

    Scales tensor values to [0, 1] by dividing by maximum absolute value
    and shifting to center at 0.5.

    Args:
        x: Input tensor with at least 3 spatial dimensions.
    """
    assert x.min() >= 0, "Input tensor must be non-negative"

    if quantile is None:
        return x / x.flatten(-3).max(-1).values[..., None, None, None]
    else:
        return (x / x.flatten(-3).quantile(quantile)[..., None, None, None]).clamp(0, 1)


def tensor_img_to_numpy(x: torch.Tensor) -> np.ndarray:
    """Convert tensor image to numpy array.

    Converts PyTorch tensor image from (C, H, W) format to numpy array
    in (H, W, C) format.

    Args:
        x: Input tensor with shape (..., C, H, W).

    Returns:
        Numpy array with shape (..., H, W, C).
    """
    return x.detach().permute(-2, -1, -3).cpu().numpy()


def to_data_str(x: bytes) -> str:
    """Convert bytes to base64-encoded string.

    Args:
        x: Input bytes.

    Returns:
        Base64-encoded ASCII string.
    """
    import base64

    return base64.b64encode(x).decode("ascii")


def img_to_png_str(img: torch.Tensor, round: bool = True) -> str:
    """Convert image tensor to base64-encoded PNG string.

    Converts tensor image to PNG format and encodes as base64 string.
    Handles single-channel images by replicating to RGB.

    Args:
        img: Image tensor with values in [0, 1] or [0, 255].
        round: Whether to round values when converting to uint8.

    Returns:
        Base64-encoded PNG string.
    """
    img = tensor_img_to_numpy(img)
    if not np.issubdtype(img.dtype, np.integer):
        img = img * (2**8 - 1)
        if round:
            img = img.round()
    img = img.clip(0, 2**8 - 1).astype("uint8")
    if img.shape[-1] == 1:
        img = img.repeat(3, -1)

    with BytesIO() as buffered:
        Image.fromarray(img, "RGB").save(buffered, format="PNG")
        png_str = to_data_str(buffered.getvalue())
    return png_str


def make_name_list(
    name: str,
    images: list[torch.Tensor] | None,
    top_count: int = 1,
    channel_names: str | list[str] | None = None,
) -> list[str]:
    """Generate list of names for image channels.

    Creates descriptive names for images organized in a grid with top_count
    rows and bottom_count columns.

    Args:
        name: Base name for images.
        images: List of image tensors. If None or empty, returns empty list.
        top_count: Number of top-level groups (rows).
        channel_names: Names for channels (columns). If None, uses letters a-z.

    Returns:
        List of formatted names like "{name} {i}{channel_name}".

    Raises:
        AssertionError: If images length is not divisible by top_count or
            if channel_names length doesn't match expected count.
    """
    if images is None or len(images) == 0:
        return []
    if len(images) == 1:
        return [name]
    else:
        if top_count == len(images):
            return [f"{name} {i}" for i in range(len(images))]
        else:
            assert len(images) % top_count == 0
            bottom_count = len(images) // top_count
            if channel_names is None:
                channel_names = "abcdefghijklmnopqrstuvwxyz"[:bottom_count]
            else:
                assert (
                    len(channel_names) == bottom_count
                ), f"Expected {bottom_count} channel names, got {len(channel_names)}"

                channel_names = [f" {channel_name}" for channel_name in channel_names]

            if top_count == 1:
                return [f"{name} {channel_name}" for channel_name in channel_names]
            else:
                return [
                    f"{name} {i}{channel_name}"
                    for i in range(top_count)
                    for channel_name in channel_names
                ]


def get_default_sans_serif_font_path() -> Path:
    """Get path to default sans-serif font using fc-match.

    Uses fontconfig to find the default sans-serif font on the system.

    Returns:
        Path object pointing to the font file.

    Raises:
        AssertionError: If font path doesn't exist.
    """
    font_path_bytes = subprocess.check_output(
        ["fc-match", "-f", "%{file}\n", "sans-serif"]
    )
    font_path_str = font_path_bytes.decode("utf-8").strip()
    p = Path(font_path_str)
    assert p.exists(), f"Font path {p} does not exist"
    return p


def text_to_image_fitted(
    text: str,
    img_size: tuple[int, int],
    font_filepath: Path = get_default_sans_serif_font_path(),
    max_font_size: int = 16,
    color: tuple[int, int, int, int] = (67, 33, 116, 155),
    transpose: bool = True,
) -> Image.Image:
    """Render text to image with automatic font size fitting.

    Creates an image with text that fits within the specified size by
    automatically reducing font size if needed.

    Args:
        text: Text string to render (supports multiline).
        img_size: Target image size as (width, height) tuple.
        font_filepath: Path to TrueType font file.
        max_font_size: Maximum font size to try.
        color: RGBA color tuple for text.
        transpose: Whether to rotate image 90 degrees clockwise.

    Returns:
        PIL Image with rendered text.
    """

    if transpose:
        img_size = tuple(reversed(img_size))

    width, height = img_size
    font_size = max_font_size

    while font_size > 1:
        font = ImageFont.truetype(str(font_filepath), size=font_size)
        # measure multiline text using multiline_textbbox
        dummy_img = Image.new("RGBA", img_size)
        draw = ImageDraw.Draw(dummy_img)
        bbox = draw.multiline_textbbox((0, 0), text, font=font)
        text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if text_width <= width and text_height <= height:
            break
        font_size -= 1

    img = Image.new("RGBA", img_size)
    draw = ImageDraw.Draw(img)
    x = (width - text_width) // 2
    y = (height - text_height) // 2
    draw.multiline_text((x, y), text, font=font, fill=color)

    if transpose:
        img = img.transpose(Image.ROTATE_90)

    return img


def make_vertical_title_img(
    titles: list[str],
    images: list[torch.Tensor] | None,
    width: int = 32,
    max_font_size: int = 24,
) -> torch.Tensor:
    """Create vertical title images for a grid of images.

    Generates title images that can be placed alongside image grids,
    automatically rotating if images are tall enough.

    Args:
        titles: List of title strings.
        images: List of image tensors. If None or empty, returns None.
        width: Width of title images in pixels.
        max_font_size: Maximum font size for titles.

    Returns:
        Grid tensor with title images, or None if no images provided.
    """
    if images is None or len(images) == 0:
        return None

    # n_imgs = len(images)
    img_height = images[0].shape[-2]

    rotate = img_height >= 64
    if not rotate:
        # width = img_height
        width = 64

    title_imgs = [
        torch.tensor(
            np.array(
                text_to_image_fitted(
                    title,
                    (width, img_height),
                    max_font_size=max_font_size,
                    color=(255, 255, 255, 255),
                    transpose=rotate,
                ).convert("RGB")
            )
        ).moveaxis(-1, 0)
        / 255.0
        for i, title in enumerate(titles)
    ]

    return torchvision.utils.make_grid(title_imgs, nrow=1)
