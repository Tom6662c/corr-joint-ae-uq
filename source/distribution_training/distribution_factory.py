# %%
from __future__ import annotations

from .parameter_description import ParametersetDescription
from .distribution_description import DistributionDescription


def get_available_distributions(
    parameterset_description: ParametersetDescription,
) -> dict[str, DistributionDescription]:
    """Get available distribution descriptions for a parameter set.

    This factory function determines which distributions can be created from
    a given parameter structure. It can be extended or replaced to support
    different distribution types or parametrizations
    (inverse banded Cholesky, etc.).

    Args:
        parameterset_description: Description of the parameter set structure.

    Returns:
        Dictionary mapping distribution names to DistributionDescription objects.
    """
    num_params = len(parameterset_description.parameter_tuple)
    distributions: dict[str, DistributionDescription] = {}

    if num_params >= 3:
        # LRD distributions (3+ parameters: loc, cov_factor, cov_diag, ...)
        distributions.update(
            {
                "m": DistributionDescription(
                    name="normal_ignore_fix_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "d": DistributionDescription(
                    name="normal_diag_plus_ignore_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "lr": DistributionDescription(
                    name="normal_lr_plus_ignore_fix_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc", "cov_factor"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "lr_lowdiag": DistributionDescription(
                    name="normal_lr_plus_ignore_fix_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=[("diag_std", 0.1)],
                    detach_indices_or_names=["loc", "cov_factor"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "lrd": DistributionDescription(
                    name="normal_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "mlrd": DistributionDescription(
                    name="normal_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "LRd": DistributionDescription(
                    name="normal_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc", "cov_factor"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "mixm": DistributionDescription(
                    name="mixture_normal_ignore_fix_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "mixd": DistributionDescription(
                    name="mixture_normal_diag_plus_ignore_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "mixlr": DistributionDescription(
                    name="mixture_normal_lr_plus_ignore_fix_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc", "cov_factor"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "mixlrd": DistributionDescription(
                    name="mixture_normal_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["loc"],
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
                "mixmlrd": DistributionDescription(
                    name="mixture_normal_diag_plus_lr",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="lrd",
                ),
            }
        )
    elif num_params == 2:
        # Diagonal distributions (2 parameters: loc, cov_diag)
        distributions.update(
            {
                "m": DistributionDescription(
                    name="normal_ignore_fix_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="d",
                ),
                "d": DistributionDescription(
                    name="normal_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["mean"],
                    affine_transform=False,
                    evaluation_function_name="d",
                ),
                "md": DistributionDescription(
                    name="normal_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="d",
                ),
                "mixm": DistributionDescription(
                    name="mixture_normal_ignore_fix_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="d",
                ),
                "mixd": DistributionDescription(
                    name="mixture_normal_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["mean"],
                    affine_transform=False,
                    evaluation_function_name="d",
                ),
                "mixmd": DistributionDescription(
                    name="mixture_normal_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="d",
                ),
            }
        )
    elif num_params == 1:
        # Mean-only distributions (1 parameter: loc)
        distributions.update(
            {
                "m": DistributionDescription(
                    name="normal_fix_diag",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=(),
                    affine_transform=False,
                    evaluation_function_name="m",
                ),
                "mixm": DistributionDescription(
                    name="raise",
                    parameterset_description=parameterset_description,
                    mask_log_prob_correction_name="masked_normal_correction",
                    kwargs=(),
                    detach_indices_or_names=["mean"],
                    affine_transform=False,
                    evaluation_function_name="m",
                ),
            }
        )

    return distributions
