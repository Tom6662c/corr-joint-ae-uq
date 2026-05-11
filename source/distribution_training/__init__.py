"""Distribution training module.

This module provides functions for creating distributions and computing losses during training, including:
- Masking utilities
- Postprocessing functions
- Distribution creation
- Parameter and distribution descriptions
- Loss computation
"""

from .masking import (
    mask_tensor,
    mask_tensor_list,
    masked_normal_log_prob_correction,
    masked_normal_entropy_correction,
    default_mask_log_prob_correction,
    default_mask_entropy_correction,
    mask_log_prob_correction_dict,
    mask_entropy_correction_dict,
)
from .postprocessing import (
    get_unit_vector,
    get_projected_vector,
    gram_schmidt,
    svd_rotation,
    fall_back_svd_rotation,
    postprocessing_dict,
    set_min_std,
    normalization_dict,
    epistemic_cov_factor,
    aleatoric_cov_factor,
    expectation,
    sampling_dict,
    contribution_dict,
)
from .distribution_creation import (
    create_normal_diag_plus_lr,
    create_mixture_normal_diag_plus_lr,
    create_normal_diag,
    create_mixture_normal_diag,
    create_normal_fix_diag,
    create_mixture_normal_fix_diag,
    create_normal_ignore_fix_diag,
    create_mixture_normal_ignore_fix_diag,
    create_normal_diag_plus_ignore_lr,
    create_mixture_normal_diag_plus_ignore_lr,
    create_normal_ignore_fix_diag_plus_lr,
    create_mixture_normal_ignore_fix_diag_plus_lr,
    create_normal_lr_plus_fix_diag,
    create_mixture_normal_lr_plus_fix_diag,
    create_normal_lr_plus_ignore_fix_diag,
    create_mixture_normal_lr_plus_ignore_fix_diag,
    CreateDistributionFunction,
    create_distribution_dict,
)
from .parameter_description import (
    DistributionParameter,
    ParametersetDescription,
)
from .distribution_description import (
    DistributionDescription,
    get_data_reduction,
    get_cov_factor_flattening,
)
from .distribution_creation import get_data_flattening
from .loss_computation import (
    loss_normalization,
    calc_projection_error,
    get_inner_dist_and_transform,
    get_inner_dist_and_transform_with_neutral_parameters,
    get_nll_and_entropy,
)
from .distribution_factory import get_available_distributions

__all__ = [
    # Masking
    "mask_tensor",
    "mask_tensor_list",
    "masked_normal_log_prob_correction",
    "masked_normal_entropy_correction",
    "default_mask_log_prob_correction",
    "default_mask_entropy_correction",
    "mask_log_prob_correction_dict",
    "mask_entropy_correction_dict",
    # Postprocessing
    "get_unit_vector",
    "get_projected_vector",
    "gram_schmidt",
    "svd_rotation",
    "fall_back_svd_rotation",
    "postprocessing_dict",
    "set_min_std",
    "normalization_dict",
    "epistemic_cov_factor",
    "aleatoric_cov_factor",
    "expectation",
    "sampling_dict",
    "contribution_dict",
    # Distribution creation
    "create_normal_diag_plus_lr",
    "create_mixture_normal_diag_plus_lr",
    "create_normal_diag",
    "create_mixture_normal_diag",
    "create_normal_fix_diag",
    "create_mixture_normal_fix_diag",
    "create_normal_ignore_fix_diag",
    "create_mixture_normal_ignore_fix_diag",
    "create_normal_diag_plus_ignore_lr",
    "create_mixture_normal_diag_plus_ignore_lr",
    "create_normal_ignore_fix_diag_plus_lr",
    "create_mixture_normal_ignore_fix_diag_plus_lr",
    "create_normal_lr_plus_fix_diag",
    "create_mixture_normal_lr_plus_fix_diag",
    "create_normal_lr_plus_ignore_fix_diag",
    "create_mixture_normal_lr_plus_ignore_fix_diag",
    "CreateDistributionFunction",
    "create_distribution_dict",
    # Parameter description
    "DistributionParameter",
    "ParametersetDescription",
    # Distribution description
    "DistributionDescription",
    "get_data_reduction",
    "get_data_flattening",
    "get_cov_factor_flattening",
    # Loss computation
    "loss_normalization",
    "calc_projection_error",
    "get_inner_dist_and_transform",
    "get_inner_dist_and_transform_with_neutral_parameters",
    "get_nll_and_entropy",
]
