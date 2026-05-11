from collections import ChainMap
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
from einops import rearrange, repeat

from source.utils.tensors import move_to_device

from ..distribution_analysis import (
    diag_var_analysis,
    get_capacitance_condition,
    get_condition_and_angles,
    get_condition_and_angles_bounds,
    svd_reduction_diag,
)
@dataclass(frozen=True)
class ParametersRecipe:
    """Recipe for creating concrete distribution parameters.

    These recipes are stored in ``dist_combinations`` and are passed directly to
    ``create_and_analyze_lrd_distribution_parameters``.

    In practice, these represent *fully specified* distributions.
    """

    m_name: str
    lr_name: str
    d_name: str
    analyze: bool
    analyze_float64: bool
    analyze_large: bool

    def __iter__(self):
        yield from (self.m_name, self.lr_name, self.d_name)


@dataclass(frozen=True)
class SvdRecipe:
    """Recipe for constructing new distributions from SVD-based combinations.

    These recipes are stored in ``svd_list`` and later *expanded* into concrete
    ``ParametersRecipe`` instances that end up in ``dist_combinations``.
    """

    name: str
    m_name: str
    lr_names: list[str]
    d_names: list[str]
    analyze: bool
    store: bool
    analyze_float64: bool
    analyze_large: bool


def eval_lrd(
    masked_prediction_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mask: torch.Tensor | None,
    n_dirs: int,
    sampled_masked_prediction_parts: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    ) = None,
    limit_storage_capacity: bool = True,
    limit_gpu_resources: bool = True,
    limit_execution_time: bool = True,
    limit_param_variations: bool = True,
    default_n_samples: int | None = None,
    no_mask_evaluation: bool = False,
    dist_name: str = "aleatoric_aew",
    fall_back_cpu: bool = True,
) -> tuple[
    dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | dict[str, Any],
    dict[str, torch.Tensor],
    dict[str, dict[str, Any]],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, ParametersRecipe],
    set[str],
    dict[str, torch.Tensor] | dict[str, Any],
    dict[str, tuple[str, int]] | dict[str, Any],
]:
    """Evaluate low-rank plus diagonal (LRD) distribution parameters.

    Unified function for both deterministic and sampled evaluation.
    If sampled_masked_prediction_parts is provided, performs sampled evaluation;
    otherwise performs deterministic evaluation.

    Args:
        masked_prediction_parts: Tuple of (mean, low_rank, diagonal) tensors.
        mask: Optional boolean mask tensor.
        n_dirs: Number of directions in low-rank component.
        sampled_masked_prediction_parts: Optional tuple of (sampled_mean, sampled_low_rank,
            sampled_diagonal) tensors. If None, performs deterministic evaluation.
        limit_storage_capacity: Whether to limit storage capacity.
        limit_gpu_resources: Whether to limit GPU resource usage.
        limit_execution_time: Whether to limit execution time.
        limit_param_variations: Whether to limit parameter variations.
        default_n_samples: Default number of samples to use (for sampled evaluation).
        no_mask_evaluation: Whether to evaluate without mask.
        dist_name: Base name for distribution.

    Returns:
        Tuple containing:
            - distribution_parameter_dict: Dictionary mapping names to parameter tuples
            - mixture_distribution_parameter_dict or empty dict
            - mean_predictions: Dictionary of mean predictions
            - distribution_parameter_info_dict: Dictionary with parameter metadata
            - analysis_dict: Dictionary with analysis results
            - eigenvalues_dict: Dictionary with eigenvalue tensors
            - angles_dict: Dictionary with angle tensors
            - dist_combinations: Dictionary mapping names to ParametersRecipe
            - Set of distribution names
            - efficient_lr_base_dict or empty dict
            - efficient_lr_dict or empty dict
    """
    # Initialize shared structures
    analysis_dict = {}
    eigenvalues_dict = {}
    angles_dict = {}
    mixture_distribution_parameter_dict = {}

    is_sampled = sampled_masked_prediction_parts is not None

    # Shared initialization: extract expected weights
    if is_sampled:
        sampled_m, sampled_lr, sampled_d = sampled_masked_prediction_parts
    expected_weights_m, expected_weights_aleatoric_lr, expected_weights_d = (
        masked_prediction_parts
    )

    # Shared: initialize mean predictions and batch size
    mean_predictions = {"ew": expected_weights_m}
    batch_size = expected_weights_aleatoric_lr.shape[0]

    # Shared: unified naming for expected weights (ew) parameters
    ew_m_name = "m_aew"
    ew_aleatoric_lr_name = f"lr_{dist_name}"
    ew_d_name = f"d_{dist_name}"

    ensemble = is_sampled and expected_weights_m.ndim == sampled_m.ndim
    if ensemble:
        ensemble_expected_weights_m = expected_weights_m
        ensemble_expected_weights_aleatoric_lr = expected_weights_aleatoric_lr
        ensemble_expected_weights_d = expected_weights_d
        expected_weights_m = expected_weights_m.mean(1)
        expected_weights_aleatoric_lr = rearrange(
            expected_weights_aleatoric_lr, "b s a ... -> b (s a) ..."
        )
        expected_weights_d = expected_weights_d.mean(1)

    m_dict = {ew_m_name: expected_weights_m}
    lr_dict = {ew_aleatoric_lr_name: expected_weights_aleatoric_lr}
    d_dict = {ew_d_name: expected_weights_d}

    keep_evaluations = {
        ew_aleatoric_lr_name: ([n_dirs], "{}_asvd{:03}"),
    }
    svd_list = [
        SvdRecipe(
            name=f"{dist_name}_asvd{n_dirs:03}",
            m_name=ew_m_name,
            lr_names=[f"{ew_aleatoric_lr_name}_asvd{n_dirs:03}"],
            d_names=[ew_d_name],
            analyze=True,
            store=True,
            analyze_float64=True,
            analyze_large=True,
        )
    ]

    dist_combinations = {
        dist_name: ParametersRecipe(
            ew_m_name, ew_aleatoric_lr_name, ew_d_name, True, True, True
        ),
    }

    lr_orthogonal_dict: dict[str, bool] = {ew_aleatoric_lr_name: False}

    # Sampled evaluation path
    if is_sampled:
        batch_size, n_samples, *_ = sampled_m.shape
        raw_cols = n_samples * (1 + n_dirs)

        default_n_samples = (
            n_samples if default_n_samples is None else default_n_samples
        )
        sampled_m_default = sampled_m[:, :default_n_samples]
        sampled_lr_default = sampled_lr[:, :default_n_samples]
        sampled_d_default = sampled_d[:, :default_n_samples]

        if limit_param_variations:
            num_keep_list = [default_n_samples]
            samples_keep_list = [default_n_samples]
        else:
            num_keep_list = (
                [
                    num
                    for num in (
                        2 ** np.arange(0, int(np.ceil(np.log2(raw_cols / n_dirs))))
                    )
                    * n_dirs
                ]
                + [
                    num
                    for num in (2 ** np.arange(0, int(np.ceil(np.log2(raw_cols / 8)))))
                    * 8
                ]
                + [default_n_samples]
            )

            num_keep_list = list(sorted({v for v in num_keep_list if v <= raw_cols}))
            samples_keep_list = np.arange(1, n_samples // 8 + 1) * 8

        default_sample_name = f"s{default_n_samples:03}"
        default_column_count = default_n_samples * (1 + n_dirs)
        m_name = f"m_{default_sample_name}"
        sampled_d_name = f"d_aleatoric_{default_sample_name}"
        aleatoric_lr_name = f"lr_aleatoric_{default_sample_name}"
        epistemic_lr_name = f"lr_epistemic_{default_sample_name}"
        joint_lr_name = f"lr_joint_{default_sample_name}"

        svd_list += [
            *(
                SvdRecipe(
                    f"joint_{default_sample_name}_jsvd{num_keep:03}",
                    m_name,
                    [f"{joint_lr_name}_jsvd{num_keep:03}"],
                    [
                        sampled_d_name,
                        f"{joint_lr_name.replace('lr_','')}_jsvd{num_keep:03}",
                    ],
                    True,
                    True,
                    num_keep in (min(num_keep_list), default_n_samples),
                    True,
                )
                for num_keep in num_keep_list
            ),
            *(
                SvdRecipe(
                    f"joint_s{num_samples:03}_jsvd{num_samples*(1+n_dirs):03}",
                    m_name,
                    [f"lr_joint_s{num_samples:03}_jsvd{num_samples*(1+n_dirs):03}"],
                    [f"d_aleatoric_s{num_samples:03}"],
                    True,
                    False,
                    False,
                    False,
                )
                for num_samples in ([] if limit_execution_time else samples_keep_list)
            ),
        ]
        if not limit_param_variations:
            svd_list += [
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_jsvd{num_keep:03}_remove_d",
                        m_name,
                        [f"{joint_lr_name}_jsvd{num_keep:03}"],
                        [sampled_d_name],
                        not limit_execution_time,
                        True,
                        num_keep in (min(num_keep_list), default_n_samples),
                        num_keep == default_n_samples,
                    )
                    for num_keep in num_keep_list
                ),
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_asvd{num_keep:03}",
                        m_name,
                        [epistemic_lr_name, f"{aleatoric_lr_name}_asvd{num_keep:03}"],
                        [
                            sampled_d_name,
                            f"{aleatoric_lr_name.replace('lr_','')}_asvd{num_keep:03}",
                        ],
                        not limit_execution_time,
                        False,
                        False,
                        False,
                    )
                    for num_keep in num_keep_list
                ),
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_asvd{num_keep:03}_remove_d",
                        m_name,
                        [f"lr_joint_{default_sample_name}_asvd{num_keep:03}"],
                        [sampled_d_name],
                        not limit_execution_time,
                        False,
                        num_keep in (min(num_keep_list), default_n_samples),
                        False,
                    )
                    for num_keep in num_keep_list
                ),
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_asvd{num_keep:03}_esvd{num_keep:03}",
                        m_name,
                        [
                            f"{epistemic_lr_name}_esvd{num_keep:03}",
                            f"{aleatoric_lr_name}_asvd{num_keep:03}",
                        ],
                        [
                            sampled_d_name,
                            f"{epistemic_lr_name.replace('lr_','')}_esvd{num_keep:03}",
                            f"{aleatoric_lr_name.replace('lr_','')}_asvd{num_keep:03}",
                        ],
                        not limit_execution_time,
                        num_keep in (min(num_keep_list), default_n_samples),
                        num_keep in (min(num_keep_list), default_n_samples),
                        False,
                    )
                    for num_keep in num_keep_list
                ),
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_asvd{num_keep:03}_esvd{num_keep:03}_remove_d",
                        m_name,
                        [
                            f"lr_joint_{default_sample_name}_asvd{num_keep:03}_esvd{num_keep:03}"
                        ],
                        [sampled_d_name],
                        not limit_execution_time,
                        False,
                        num_keep in (min(num_keep_list), default_n_samples),
                        False,
                    )
                    for num_keep in num_keep_list
                ),
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_aew_esvd{num_keep:03}",
                        m_name,
                        [
                            f"{epistemic_lr_name}_esvd{num_keep:03}",
                            ew_aleatoric_lr_name,
                        ],
                        [
                            ew_d_name,
                            f"{epistemic_lr_name.replace('lr_','')}_esvd{num_keep:03}",
                        ],
                        not limit_execution_time,
                        False,
                        num_keep in (min(num_keep_list), default_n_samples),
                        False,
                    )
                    for num_keep in num_keep_list
                ),
                *(
                    SvdRecipe(
                        f"joint_{default_sample_name}_aew_esvd{num_keep:03}_remove_d",
                        m_name,
                        [f"lr_joint_{default_sample_name}_aew_esvd{num_keep:03}"],
                        [ew_d_name],
                        not limit_execution_time,
                        False,
                        num_keep in (min(num_keep_list), default_n_samples),
                        False,
                    )
                    for num_keep in num_keep_list
                ),
            ]

        for num_samples_keep in samples_keep_list:
            expected_aleatoric_lr_reduced = rearrange(
                sampled_lr[:, :num_samples_keep], "b s a ... -> b (s a) ..."
            ) / np.sqrt(num_samples_keep)
            sampled_m_reduced = sampled_m[:, :num_samples_keep]
            expected_m_reduced = sampled_m_reduced.mean(1)
            expected_d_reduced = sampled_d[:, :num_samples_keep].mean(1)

            expected_epistemic_lr_reduced = (
                sampled_m_reduced - expected_m_reduced.unsqueeze(1)
            ) / np.sqrt(num_samples_keep + 1)
            expected_joint_lr_reduced = torch.cat(
                (expected_aleatoric_lr_reduced, expected_epistemic_lr_reduced), 1
            )
            expected_weights_joint_lr_reduced = torch.cat(
                (expected_weights_aleatoric_lr, expected_epistemic_lr_reduced), 1
            )

            sample_name = f"s{num_samples_keep:03}"
            sample_m_name = f"m_{sample_name}"
            sample_aleatoric_lr_name = f"lr_aleatoric_{sample_name}"
            sample_epistemic_lr_name = f"lr_epistemic_{sample_name}"
            sample_joint_lr_name = f"lr_joint_{sample_name}"
            sample_ew_joint_lr_name = f"lr_joint_{sample_name}_aew"
            sample_d_name = f"d_aleatoric_{sample_name}"

            mean_predictions[sample_name] = expected_m_reduced

            m_dict[sample_m_name] = expected_m_reduced
            d_dict[sample_d_name] = expected_d_reduced
            lr_dict.update(
                {
                    sample_aleatoric_lr_name: expected_aleatoric_lr_reduced,
                    sample_epistemic_lr_name: expected_epistemic_lr_reduced,
                    sample_joint_lr_name: expected_joint_lr_reduced,
                    sample_ew_joint_lr_name: expected_weights_joint_lr_reduced,
                }
            )
            lr_orthogonal_dict.update(
                {
                    sample_aleatoric_lr_name: False,
                    sample_epistemic_lr_name: False,
                    sample_joint_lr_name: False,
                    sample_ew_joint_lr_name: False,
                }
            )

            is_default = num_samples_keep == default_n_samples

            dist_combinations.update(
                {
                    f"aleatoric_{sample_name}": ParametersRecipe(
                        sample_m_name,
                        sample_aleatoric_lr_name,
                        sample_d_name,
                        not limit_execution_time or is_default,
                        False,
                        False,
                    ),
                    f"joint_{sample_name}_aew": ParametersRecipe(
                        ew_m_name,
                        sample_ew_joint_lr_name,
                        ew_d_name,
                        not limit_execution_time or is_default,
                        False,
                        False,
                    ),
                    f"joint_{sample_name}": ParametersRecipe(
                        sample_m_name,
                        sample_joint_lr_name,
                        sample_d_name,
                        not limit_execution_time or is_default,
                        False,
                        False,
                    ),
                }
            )

        keep_evaluations.update(
            {
                aleatoric_lr_name: (num_keep_list, "{}_asvd{:03}"),
                epistemic_lr_name: (num_keep_list, "{}_esvd{:03}"),
                joint_lr_name: (num_keep_list + [default_column_count], "{}_jsvd{:03}"),
            }
        )

        mixture_distribution_parameter_dict[f"mixture_joint_{default_sample_name}"] = (
            sampled_m_default,
            sampled_lr_default,
            sampled_d_default,
        )
        mixture_distribution_parameter_dict[
            f"mixture_joint_{default_sample_name}_aew"
        ] = (
            sampled_m_default,
            repeat(
                expected_weights_aleatoric_lr,
                "b ... -> b s ...",
                s=sampled_lr_default.shape[1],
            ),
            repeat(
                expected_weights_d,
                "b ... -> b s ...",
                s=sampled_lr_default.shape[1],
            ),
        )
        if ensemble:
            mixture_distribution_parameter_dict["mixture_ensemble_joint_aew"] = (
                ensemble_expected_weights_m,
                ensemble_expected_weights_aleatoric_lr,
                ensemble_expected_weights_d,
            )

    extra_d_dict = {}
    extra_lr_dict = {}

    efficient_lr_base_dict = {}
    efficient_lr_dict = {}

    for name, lr in lr_dict.items():
        num_keep_list, basename = keep_evaluations.get(
            name, (None, f"{{}}_{name[3]}svd{{:03}}")
        )

        try:
            inner_keep_dict, all_vectors_keep, analysis, eigenvalues = (
                svd_reduction_diag(
                    lr,
                    num_keep_list=num_keep_list,
                    prefix=name,
                    rotate_all=not limit_execution_time,
                )
            )
        except RuntimeError as e:
            if fall_back_cpu:
                print(f"Falling back to CPU for {name} because of {e}")
                device = lr.device
                retval = svd_reduction_diag(
                    lr.cpu(),
                    num_keep_list=num_keep_list,
                    prefix=name,
                    rotate_all=not limit_execution_time,
                )

                inner_keep_dict, all_vectors_keep, analysis, eigenvalues = (
                    move_to_device(retval, device)
                )

            else:
                raise e

        if num_keep_list is not None:
            efficient_lr_base_dict[f"{name}_{name[3]}svd"] = all_vectors_keep
        analysis_dict.update(analysis)
        eigenvalues_dict.update(eigenvalues)

        for num_keep, (
            vectors_keep,
            eigenvalues_keep,
            diag_remove,
        ) in inner_keep_dict.items():
            extra_name = basename.format(name, num_keep)
            extra_d_dict[extra_name.strip("lr_")] = diag_remove
            eigenvalues_dict[extra_name] = eigenvalues_keep
            extra_lr_dict[extra_name] = vectors_keep
            lr_orthogonal_dict[extra_name] = True

            efficient_lr_dict[extra_name] = (
                f"{name}_{name[3]}svd",
                vectors_keep.shape[1],
            )

    lr_dict.update(extra_lr_dict)
    all_d_dict = ChainMap(d_dict, extra_d_dict)
    relevant_names = set()

    for svd_recipe in svd_list:
        if svd_recipe.store:
            relevant_names.add(svd_recipe.name)

        if len(svd_recipe.lr_names) == 1:
            (selected_lr_name,) = svd_recipe.lr_names
            lr = lr_dict[selected_lr_name]
        else:
            selected_lr_name = f"lr_{svd_recipe.name}"
            lr = torch.cat([lr_dict[n] for n in svd_recipe.lr_names], 1)
            lr_dict[selected_lr_name] = lr
            lr_orthogonal_dict[selected_lr_name] = False

        if len(svd_recipe.d_names) == 1:
            (selected_d_name,) = svd_recipe.d_names
            d = d_dict[selected_d_name]
        else:
            selected_d_name = f"d_{svd_recipe.name}"
            d = sum(all_d_dict[n] for n in svd_recipe.d_names)
            d_dict[selected_d_name] = d

        dist_combinations[svd_recipe.name] = ParametersRecipe(
            svd_recipe.m_name,
            selected_lr_name,
            selected_d_name,
            svd_recipe.analyze,
            svd_recipe.analyze_float64,
            svd_recipe.analyze_large,
        )

    distribution_parameter_dict = {}
    distribution_parameter_info_dict = {}

    for name, recipe in dist_combinations.items():
        distribution_parameter_dict[name] = (
            create_and_analyze_lrd_distribution_parameters(
                name,
                recipe,
                m_dict,
                lr_dict,
                d_dict,
                analysis_dict,
                eigenvalues_dict,
                angles_dict,
                mask,
                batch_size,
                no_mask_evaluation,
                limit_execution_time,
                limit_gpu_resources,
                limit_storage_capacity,
            )
        )
        distribution_parameter_info_dict[name] = {
            "cov_factor": lr_orthogonal_dict[recipe.lr_name]
        }

    return (
        distribution_parameter_dict,
        mixture_distribution_parameter_dict,
        mean_predictions,
        distribution_parameter_info_dict,
        analysis_dict,
        eigenvalues_dict,
        angles_dict,
        dist_combinations,
        relevant_names,
        efficient_lr_base_dict,
        efficient_lr_dict,
    )


def create_and_analyze_lrd_distribution_parameters(
    name: str,
    recipe: ParametersRecipe,
    m_dict: dict[str, torch.Tensor],
    lr_dict: dict[str, torch.Tensor],
    d_dict: dict[str, torch.Tensor],
    analysis_dict: dict[str, torch.Tensor],
    eigenvalues_dict: dict[str, torch.Tensor],
    angles_dict: dict[str, torch.Tensor],
    mask: torch.Tensor | None,
    batch_size: int,
    no_mask_evaluation: bool,
    limit_execution_time: bool,
    limit_gpu_resources: bool,
    limit_storage_capacity: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create and optionally analyze LRD (Low-Rank-Diagonal) distribution parameters.

    Creates distribution parameters from dictionaries and optionally performs
    analysis including condition numbers, eigengaps, and angles.

    Args:
        name: Name of the distribution.
        recipe: ParametersRecipe object containing parameter names and analysis flags.
        m_dict: Dictionary of mean parameters.
        lr_dict: Dictionary of low-rank parameters.
        d_dict: Dictionary of diagonal parameters.
        analysis_dict: Dictionary to update with analysis results.
        eigenvalues_dict: Dictionary to update with eigenvalue tensors.
        angles_dict: Dictionary to update with angle tensors.
        mask: Optional boolean mask tensor for evaluation.
        batch_size: Batch size.
        no_mask_evaluation: Whether to evaluate without mask.
        limit_execution_time: Whether to limit execution time.
        limit_gpu_resources: Whether to limit GPU resources.
        limit_storage_capacity: Whether to limit storage capacity.

    Returns:
        Tuple of (mean, low_rank, diagonal) parameter tensors.
    """
    extra_angles_dict = {}

    distribution_params = (
        m_dict[recipe.m_name],
        lr_dict[recipe.lr_name],
        d_dict[recipe.d_name],
    )

    if recipe.analyze:
        if recipe.lr_name not in eigenvalues_dict:
            _, _, analysis, eigenvalues = svd_reduction_diag(
                lr_dict[recipe.lr_name],
                prefix=recipe.lr_name,
            )
            analysis_dict.update(analysis)
            eigenvalues_dict.update(eigenvalues)

        analysis, eigenvalues = diag_var_analysis(
            d_dict[recipe.d_name], mask, prefix=recipe.d_name
        )
        analysis_dict.update(analysis)
        eigenvalues_dict.update(eigenvalues)

        (
            (
                analysis_dict[f"{name}_min_cond"],
                analysis_dict[f"{name}_max_cond"],
            ),
            eigengap_lower_bound,
            angles_dict[f"{name}_max"],
            (
                analysis_dict[f"{name}_min_smallest_eigval"],
                analysis_dict[f"{name}_max_smallest_eigval"],
            ),
            (
                analysis_dict[f"{name}_min_largest_eigval"],
                analysis_dict[f"{name}_max_largest_eigval"],
            ),
        ) = get_condition_and_angles_bounds(
            eigenvalues_dict[recipe.lr_name],
            eigenvalues_dict[recipe.d_name],
        )

        condition_dtypes = [torch.float32, torch.float64]

        if not limit_execution_time:
            for dtype in condition_dtypes:
                _, dtype_name = str(dtype).split(".")
                analysis_dict[f"{name}_numerical_{dtype_name}_cap_cond"] = (
                    get_capacitance_condition(
                        lr_dict[recipe.lr_name].to(dtype),
                        d_dict[recipe.d_name].to(dtype),
                    )
                )

        condition_dtypes = [torch.float32]
        if recipe.analyze_float64:
            condition_dtypes.append(torch.float64)

        if not limit_gpu_resources:
            for dtype in condition_dtypes:
                _, dtype_name = str(dtype).split(".")

                if no_mask_evaluation or batch_size > 1:
                    (
                        analysis_dict[f"{name}_no_mask_numerical_{dtype_name}_cond"],
                        extra_angles_dict[f"{name}_no_mask_numerical_{dtype_name}"],
                    ) = get_condition_and_angles(
                        distribution_params,
                        dtype=dtype,
                        calc_angles=not limit_storage_capacity or recipe.analyze_large,
                    )

                if batch_size == 1:
                    (
                        analysis_dict[f"{name}_numerical_{dtype_name}_cond"],
                        extra_angles_dict[f"{name}_numerical_{dtype_name}"],
                    ) = get_condition_and_angles(
                        distribution_params,
                        mask=mask,
                        dtype=dtype,
                        calc_angles=not limit_storage_capacity or recipe.analyze_large,
                    )

        if not limit_storage_capacity or recipe.analyze_large:
            angles_dict = {k: v for k, v in extra_angles_dict.items() if v is not None}

    return distribution_params
