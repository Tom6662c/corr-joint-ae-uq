import math
from collections.abc import Sequence
import torch
from einops import rearrange, reduce


def mask_tensor(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    replacement_value: float,
    spatial_dims: str = "h w",
) -> torch.Tensor:
    """Apply mask to tensor, replacing masked regions with a constant value.

    Args:
        tensor: Input tensor with shape (b, ..., c, *spatial_dims).
        mask: Boolean mask tensor.
        replacement_value: Value to use for masked regions.
        spatial_dims: String describing spatial dimensions.

    Returns:
        Masked tensor with same shape as input.
    """
    assert "b" not in spatial_dims
    transposed_tensor = rearrange(
        tensor, f"b ... c {spatial_dims} -> ... b c {spatial_dims}"
    )
    replaced_tensor = torch.where(
        mask, transposed_tensor, tensor.new_tensor(replacement_value)
    )
    return rearrange(
        replaced_tensor, f"... b c {spatial_dims} -> b ... c {spatial_dims}"
    )


def mask_tensor_list(
    mask: torch.Tensor,
    channels: int,
    tensors: Sequence[torch.Tensor],
    neutral_elements: Sequence[float],
    spatial_dims: str = "h w",
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Apply masks to a list of tensors and compute foreground count.

    Args:
        mask: Boolean mask tensor.
        channels: Number of channels.
        tensors: List of tensors to mask.
        neutral_elements: List of neutral values for each tensor.
        spatial_dims: String describing spatial dimensions.

    Returns:
        Tuple of (masked_tensors, foreground_count).
    """

    masked_tensors = [
        mask_tensor(tensor, mask, neutral_element, spatial_dims=spatial_dims)
        for tensor, neutral_element in zip(tensors, neutral_elements, strict=True)
    ]

    foreground_count = (
        reduce(
            mask.type(tensors[0].dtype),
            f"...  c {spatial_dims} -> ...",
            "sum",
        )
        * channels
    )
    return masked_tensors, foreground_count


def masked_normal_log_prob_correction(
    nll: torch.Tensor, foreground_count: torch.Tensor, total_count: int
) -> torch.Tensor:
    """Correct negative log-likelihood for masked regions in normal distribution.

    Args:
        nll: Negative log-likelihood tensor.
        foreground_count: Number of foreground (unmasked) elements.
        total_count: Total number of elements.

    Returns:
        Corrected NLL tensor.
    """
    dimensionality_constant = 0.5 * (math.log(2 * math.pi))
    return nll + dimensionality_constant * (total_count - foreground_count)


def masked_normal_entropy_correction(
    entropy: torch.Tensor, foreground_count: torch.Tensor, total_count: int
) -> torch.Tensor:
    """Correct entropy for masked regions in normal distribution.

    Args:
        entropy: Entropy tensor.
        foreground_count: Number of foreground (unmasked) elements.
        total_count: Total number of elements.

    Returns:
        Corrected entropy tensor.
    """
    dimensionality_constant = 0.5 * (1 + math.log(2 * math.pi))
    return entropy - dimensionality_constant * (total_count - foreground_count)


def default_mask_log_prob_correction(
    log_prob: torch.Tensor, foreground_count: torch.Tensor, total_count: int
) -> torch.Tensor:
    """Default (no-op) log probability correction.

    Args:
        log_prob: Log probability tensor.
        foreground_count: Number of foreground elements.
        total_count: Total number of elements.

    Returns:
        Unchanged log probability.
    """
    return log_prob


def default_mask_entropy_correction(
    entropy: torch.Tensor, foreground_count: torch.Tensor, total_count: int
) -> torch.Tensor:
    """Default (no-op) entropy correction.

    Args:
        entropy: Entropy tensor.
        foreground_count: Number of foreground elements.
        total_count: Total number of elements.

    Returns:
        Unchanged entropy.
    """
    return entropy


mask_log_prob_correction_dict = {
    "default_mask_log_prob_correction": default_mask_log_prob_correction,
    "masked_normal_log_prob_correction": masked_normal_log_prob_correction,
}

mask_entropy_correction_dict = {
    "default_mask_entropy_correction": default_mask_entropy_correction,
    "masked_normal_entropy_correction": masked_normal_entropy_correction,
}
