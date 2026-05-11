from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
from einops import repeat

from ..distribution_analysis import diag_std_analysis, diag_var_analysis
@dataclass(frozen=True)
class DiagRecipe:
    """Recipe for creating diagonal-only distribution parameters.

    Used internally in ``eval_d`` to keep track of which mean/diagonal
    parameters to combine and whether to analyze them.
    """

    m_name: str
    d_name: str
    analyze: bool

    def __iter__(self):
        yield from (self.m_name, self.d_name)

    @property
    def analyze_large(self) -> bool:
        """Whether to analyze even with resource limits."""
        return False


def eval_d(
    masked_prediction_parts: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor | None,
    n_dirs: int,
    sampled_masked_prediction_parts: tuple[torch.Tensor, torch.Tensor] | None = None,
    limit_storage_capacity: bool = True,
    limit_gpu_resources: bool = True,
    limit_execution_time: bool = True,
    limit_param_variations: bool = True,
    default_n_samples: int | None = None,
) -> tuple[
    dict[str, tuple[torch.Tensor, torch.Tensor]],
    dict[str, tuple[torch.Tensor, torch.Tensor]] | dict[str, Any],
    dict[str, torch.Tensor],
    dict[str, Any],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, tuple[str, str, bool]],
    set[str],
    dict[str, Any],
    dict[str, Any],
]:
    """Evaluate diagonal-only distribution parameters.

    Unified function for both deterministic and sampled evaluation.
    If sampled_masked_prediction_parts is provided, performs sampled evaluation;
    otherwise performs deterministic evaluation.

    Args:
        masked_prediction_parts: Tuple of (mean, diagonal) tensors.
        mask: Optional boolean mask tensor.
        n_dirs: Number of directions (not used).
        sampled_masked_prediction_parts: Optional tuple of (sampled_mean, sampled_diagonal) tensors.
            If None, performs deterministic evaluation.
        limit_storage_capacity: Whether to limit storage capacity.
        limit_gpu_resources: Whether to limit GPU resources.
        limit_execution_time: Whether to limit execution time.
        limit_param_variations: Whether to limit parameter variations.
        default_n_samples: Default number of samples to use (for sampled evaluation).

    Returns:
        Tuple containing:
            - distribution_parameter_dict: Dictionary mapping names to (mean, diagonal) tuples
            - mixture_distribution_parameter_dict or empty dict
            - mean_predictions: Dictionary of mean predictions
            - Empty dict (for parameter info)
            - analysis_dict: Dictionary with analysis results
            - eigenvalues_dict: Dictionary with eigenvalue tensors
            - Empty dict (for angles)
            - dist_combinations: Dictionary mapping names to (m_name, d_name, analyze) tuples
            - Set of distribution names
            - Empty dict (for efficient LR base)
            - Empty dict (for efficient LR dict)
    """
    analysis_dict = {}
    eigenvalues_dict = {}
    mixture_distribution_parameter_dict = {}

    is_sampled = sampled_masked_prediction_parts is not None

    if is_sampled:
        sampled_m, sampled_d = sampled_masked_prediction_parts
    expected_weights_m, expected_weights_d = masked_prediction_parts

    mean_predictions = {"ew": expected_weights_m}

    dist_name = "aleatoric_aew"
    ew_m_name = "m_aew"
    ew_d_name = "d_aleatoric_aew"

    ensemble = is_sampled and expected_weights_m.ndim == sampled_m.ndim
    if ensemble:
        ensemble_expected_weights_m = expected_weights_m
        ensemble_expected_weights_d = expected_weights_d
        expected_weights_m = expected_weights_m.mean(1)
        expected_weights_d = expected_weights_d.mean(1)

    expected_weights_var = torch.square(expected_weights_d)

    m_dict = {ew_m_name: expected_weights_m}
    d_dict = {ew_d_name: expected_weights_d}

    dist_combinations = {
        dist_name: DiagRecipe(ew_m_name, ew_d_name, True),
    }

    # If sampled parameters provided, use sampled evaluation logic
    if is_sampled:
        batch_size, n_samples, *_ = sampled_m.shape

        default_n_samples = (
            n_samples if default_n_samples is None else default_n_samples
        )

        samples_keep_list = np.arange(1, n_samples // 8 + 1) * 8

        sampled_m_default = sampled_m[:, :default_n_samples]
        sampled_d_default = sampled_d[:, :default_n_samples]

        for num_samples_keep in samples_keep_list:

            sampled_m_reduced = sampled_m[:, :num_samples_keep]
            expected_m_reduced = sampled_m_reduced.mean(1)
            epistemic_d_var_reduced = torch.var(sampled_m_reduced, 1, unbiased=False)

            expected_d_var_reduced = torch.square(sampled_d[:, :num_samples_keep]).mean(
                1
            )

            joint_d_std_reduced = torch.sqrt(
                expected_d_var_reduced + epistemic_d_var_reduced
            )

            joint_ew_d_std_reduced = torch.sqrt(
                expected_weights_var + epistemic_d_var_reduced
            )

            sample_name = f"s{num_samples_keep:03}"
            sample_m_name = f"m_{sample_name}"
            sample_aleatoric_d_name = f"d_aleatoric_{sample_name}"
            sample_epistemic_d_name = f"d_epistemic_{sample_name}"
            sample_joint_d_name = f"d_joint_{sample_name}"
            sample_ew_joint_d_name = f"d_joint_{sample_name}_aew"

            mean_predictions[sample_name] = expected_m_reduced

            m_dict[sample_m_name] = expected_m_reduced
            d_dict[sample_aleatoric_d_name] = torch.sqrt(expected_d_var_reduced)
            d_dict[sample_epistemic_d_name] = torch.sqrt(epistemic_d_var_reduced)
            d_dict[sample_joint_d_name] = joint_d_std_reduced
            d_dict[sample_ew_joint_d_name] = joint_ew_d_std_reduced

            is_default = num_samples_keep == default_n_samples

            dist_combinations.update(
                {
                    f"aleatoric_{sample_name}": DiagRecipe(
                        sample_m_name,
                        sample_aleatoric_d_name,
                        not limit_execution_time or is_default,
                    ),
                    f"joint_{sample_name}_aew": DiagRecipe(
                        ew_m_name,
                        sample_ew_joint_d_name,
                        not limit_execution_time or is_default,
                    ),
                    f"joint_{sample_name}": DiagRecipe(
                        sample_m_name,
                        sample_joint_d_name,
                        not limit_execution_time or is_default,
                    ),
                }
            )

        default_sample_name = f"s{default_n_samples:03}"

        mixture_distribution_parameter_dict[f"mixture_joint_{default_sample_name}"] = (
            sampled_m_default,
            sampled_d_default,
        )
        mixture_distribution_parameter_dict[
            f"mixture_joint_{default_sample_name}_aew"
        ] = (
            sampled_m_default,
            repeat(
                expected_weights_d, "b ... -> b s ...", s=sampled_d_default.shape[1]
            ),
        )

        if ensemble:
            mixture_distribution_parameter_dict["mixture_ensemble_joint_aew"] = (
                ensemble_expected_weights_m,
                ensemble_expected_weights_d,
            )

    distribution_parameter_dict = {}

    for name, recipe in dist_combinations.items():
        distribution_parameter_dict[name] = (
            m_dict[recipe.m_name],
            d_dict[recipe.d_name],
        )

        if recipe.analyze and recipe.d_name not in d_dict:
            analysis, eigenvalues = diag_std_analysis(
                d_dict[recipe.d_name], mask, prefix=recipe.d_name
            )
            analysis_dict.update(analysis)
            eigenvalues_dict.update(eigenvalues)

    relevant_names = set(distribution_parameter_dict.keys())

    return (
        distribution_parameter_dict,
        mixture_distribution_parameter_dict,
        mean_predictions,
        {},
        analysis_dict,
        eigenvalues_dict,
        {},
        dist_combinations,
        relevant_names,
        {},
        {},
    )
