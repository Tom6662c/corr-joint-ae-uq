import torch


def get_l1_l2(error: torch.Tensor, axis: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L1 and L2 error metrics.

    Args:
        error: Error tensor.
        axis: Axis along which to compute mean.

    Returns:
        Tuple of (L1 error, L2 error) tensors.
    """
    l2 = error.square().mean(axis).sqrt()
    l1 = error.abs().mean(axis)
    return l1, l2


def base_metrics(
    prediction: torch.Tensor,
    masked_gt: torch.Tensor,
    mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Compute base error metrics (L1, L2) for predictions.

    Computes L1 and L2 errors on flattened predictions and optionally
    on masked foreground regions.

    Args:
        prediction: Predicted tensor.
        masked_gt: Ground truth tensor (may be masked).
        mask: Optional boolean mask tensor for foreground regions.

    Returns:
        Dictionary with keys "l1", "l2", and optionally
        "combined_fg_l1", "combined_fg_l2".
    """
    difference = prediction - masked_gt

    error = difference.flatten(1)
    error_dict = dict(zip(("l1", "l2"), get_l1_l2(error, axis=-1), strict=True))

    if mask is not None:
        if mask.ndim < difference.ndim:
            error = difference[..., mask]

            distances = get_l1_l2(error, axis=-1)

        else:
            distances_raw = [
                torch.stack(get_l1_l2(single_difference[single_mask], axis=0))
                for single_difference, single_mask in zip(difference, mask)
            ]

            distances = torch.stack(distances_raw, dim=1)

        error_dict.update(
            zip(
                ("combined_fg_l1", "combined_fg_l2"),
                distances,
                strict=True,
            ),
        )

        # difference, mask = torch.broadcast_tensors(difference, mask)

        # torch.mdifference.abs()

    return error_dict
