"""Distribution evaluation module.

This module provides functions for evaluating distribution parameters, including:
- Error metrics (L1, L2)
- Distribution evaluation (LRD, diagonal, mean)
"""

from .error_metrics import get_l1_l2, base_metrics
from .lrd_evaluation import (
    eval_lrd,
    create_and_analyze_lrd_distribution_parameters,
    ParametersRecipe,
    SvdRecipe,
)
from .diagonal_evaluation import eval_d
from .mean_evaluation import eval_m

__all__ = [
    # Error metrics
    "get_l1_l2",
    "base_metrics",
    # LRD evaluation & recipes
    "eval_lrd",
    "create_and_analyze_lrd_distribution_parameters",
    "ParametersRecipe",
    "SvdRecipe",
    # Diagonal evaluation
    "eval_d",
    # Mean evaluation
    "eval_m",
]
