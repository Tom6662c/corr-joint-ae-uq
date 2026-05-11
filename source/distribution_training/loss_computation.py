# %%
from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import torch
import torch.distributions as D
from einops import rearrange

from .distribution_description import DistributionDescription


def loss_normalization(loss: torch.Tensor) -> torch.Tensor:
    """Normalize loss by its detached value.

    Args:
        loss: Loss tensor.

    Returns:
        Normalized loss tensor.
    """
    return loss / loss.detach()


def calc_projection_error(
    target: torch.Tensor,
    prediction: torch.Tensor,
    cov_factor: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Calculate projection error metrics.

    Computes error norm and projection error onto covariance factor subspace.

    Args:
        target: Target tensor.
        prediction: Prediction tensor.
        cov_factor: Optional covariance factor matrix.

    Returns:
        Dictionary with error metrics.
    """
    result_dict = {}

    error = target - prediction

    result_dict["normalized_error"] = torch.norm(error, dim=-1)

    if cov_factor is not None:
        # normed_cov_factor = cov_factor / cov_factor.norm(dim=1, keepdim=True)
        # desired_identity = torch.einsum(
        #     "...ri,...rj->...ij", normed_cov_factor, normed_cov_factor
        # )
        # true_identity = torch.eye(cov_factor.shape[-1], device=cov_factor.device)
        # max_difference = torch.abs(desired_identity - true_identity).max().item()
        # if max_difference > 1e-3:
        #     print(
        #         f"Warning: Covariance factor is not orthogonal. Max difference: {max_difference:.6f}"
        #     )
        #     return result_dict

        normalized_cov_factor = cov_factor / torch.norm(
            cov_factor, dim=-2, keepdim=True
        )

        projection_error = error - torch.einsum(
            "...sr,...r->...s",
            normalized_cov_factor,
            torch.einsum("...sr,...s->...r", normalized_cov_factor, error),
        )
        result_dict["normalized_projection_error"] = torch.norm(
            projection_error, dim=-1
        )

        result_dict["relative_recon_error"] = (
            result_dict["normalized_projection_error"] / result_dict["normalized_error"]
        )

        result_dict["squared_relative_recon_error"] = torch.square(
            result_dict["relative_recon_error"]
        )

    return result_dict


def get_inner_dist_and_transform(
    dist: D.Distribution,
) -> tuple[D.Distribution, D.ComposeTransform]:
    """Extract inner distribution and compose transforms.

    Args:
        dist: Distribution (possibly transformed).

    Returns:
        Tuple of (inner_distribution, composed_transforms).
    """
    inner_dist = dist
    transform_list = []
    while isinstance(inner_dist, torch.distributions.TransformedDistribution):
        transform_list.extend(
            inner_dist.transforms
        )  # test if order is correct required
        inner_dist = inner_dist.base_dist
    transform = torch.distributions.transforms.ComposeTransform(transform_list)

    return inner_dist, transform


def get_inner_dist_and_transform_with_neutral_parameters(
    distribution_description: DistributionDescription,
    prediction_parts: Sequence[torch.Tensor],
    data_shape: tuple[int, ...],
) -> tuple[D.Distribution, D.ComposeTransform]:
    """Get inner distribution and transforms using neutral parameters.

    Args:
        distribution_description: Description of distribution.
        prediction_parts: Prediction parameter tensors.
        data_shape: Shape of data.

    Returns:
        Tuple of (inner_distribution, composed_transforms).
    """
    neutral_parameters = (
        distribution_description.parameterset_description.get_neutral_parameters(
            prediction_parts
        )
    )
    dist = distribution_description.create_distribution(
        *neutral_parameters, data_shape=data_shape
    )
    inner_dist, transform = get_inner_dist_and_transform(dist)
    return inner_dist, transform


def get_nll_and_entropy(
    distribution_description: DistributionDescription,
    prediction_parts: Sequence[torch.Tensor],
    masked_gt: torch.Tensor | None,
    parameter_infos: dict[str, Any],
    data_shape: tuple[int, ...],
    foreground_count: torch.Tensor | None = None,
    total_count: int | None = None,
    extended_evaluation: bool = True,
    full_entropy_evaluation: bool = False,
    mc_samples: int = 64 * 64,
    mc_split: int = 8,
    cross_component_split: int = 16,
    return_divergence: bool = False,
    return_projection_error: bool = True,
    sample_sigmas: Sequence[float] = (),
    sample_direction_max: int | None = None,
    random_samples: int = 0,
    fallback_svd_rotation: bool = False,
) -> dict[str, Any]:
    """Compute negative log-likelihood and entropy from distribution predictions.

    Args:
        distribution_description: Description of distribution to create.
        prediction_parts: Predicted parameter tensors.
        masked_gt: Masked ground truth tensor (optional).
        parameter_infos: Dictionary with parameter information.
        data_shape: Shape of data.
        foreground_count: Number of foreground (unmasked) elements.
        total_count: Total number of elements.
        extended_evaluation: Whether to compute extended metrics.
        full_entropy_evaluation: Whether to compute full entropy evaluation.
        mc_samples: Number of Monte Carlo samples for entropy estimation.
        mc_split: Split size for MC estimation.
        cross_component_split: Split size for cross-component evaluation.
        return_divergence: Whether to return divergence metrics.
        return_projection_error: Whether to compute projection error.
        sample_sigmas: Sigma values for sampling visualization.
        sample_direction_max: Maximum number of directions for sampling.
        random_samples: Number of random samples to generate.
        fallback_svd_rotation: Whether to fallback to SVD rotation.

    Returns:
        Dictionary with NLL, entropy, and other metrics.
    """
    result_dict = {}

    try:

        dist = distribution_description.create_distribution(
            *prediction_parts,
            data_shape=data_shape,
            fallback_svd_rotation=fallback_svd_rotation,
        )

        ll_raw = None if masked_gt is None else dist.log_prob(masked_gt)

    except (ValueError, RuntimeError) as e:
        pass
    else:
        inner_dist, transform = get_inner_dist_and_transform(dist)

        try:
            entropy_raw = inner_dist.entropy()
        except NotImplementedError as e:
            entropy_raw = None

        if foreground_count is not None and total_count is not None:
            if ll_raw is None:
                nll = None
            else:
                ll = distribution_description.parameterset_description.mask_log_prob_correction(
                    ll_raw,
                    foreground_count,
                    total_count,
                )
                nll = -ll

            entropy = (
                None
                if entropy_raw is None
                else (
                    distribution_description.parameterset_description.mask_entropy_correction(
                        entropy_raw,
                        foreground_count,
                        total_count,
                    )
                )
            )
        else:
            nll = None if ll_raw is None else -ll_raw
            entropy = entropy_raw

        result_dict.update(nll=nll, entropy=entropy)

    orthogonal = parameter_infos.get("cov_factor", None)

    do_sigma_samples = (
        len(sample_sigmas) > 0 and sample_direction_max != 0 and orthogonal
    )
    return_projection_error = return_projection_error and masked_gt is not None

    if do_sigma_samples or return_projection_error:
        transformed_parameters = distribution_description.get_transformed_parameters(
            *prediction_parts,
            data_shape=data_shape,
        )

        mean = distribution_description.distribution_function.get_mean(
            transformed_parameters
        )

        cov_factor = distribution_description.distribution_function.get_cov_factor(
            transformed_parameters
        )

    if random_samples > 0:
        samples = dist.rsample((random_samples,))
        result_dict["random_samples"] = rearrange(samples, "r b ... -> b r ...")

    if do_sigma_samples:
        sample_direction = cov_factor.shape[-1]
        if sample_direction_max is not None:
            sample_direction = min(sample_direction, sample_direction_max)

        selected_cov_factors = cov_factor[..., :sample_direction]

        sample_deltas = selected_cov_factors.unsqueeze(-1) * torch.tensor(
            sample_sigmas, device=cov_factor.device
        )

        flat_sigma_samples = mean + rearrange(sample_deltas, "... r s -> r s ...")

        result_dict["sigma_samples"] = flat_sigma_samples.reshape(
            (sample_direction, len(sample_sigmas), -1, *data_shape)
        ).moveaxis(2, 0)

    if return_projection_error:
        target = distribution_description.get_transformed_target(
            masked_gt, data_shape=data_shape
        )

        result_dict.update(
            calc_projection_error(target, mean, cov_factor if orthogonal else None)
        )

    result_dict = {k: v for k, v in result_dict.items() if v is not None}
    return result_dict
