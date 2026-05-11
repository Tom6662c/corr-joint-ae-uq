"""Distribution analysis module.

This module provides functions for analyzing distributions, including:
- SVD reduction and diagonal analysis
- Eigenvalue bounds and condition numbers
"""

from .svd_analysis import (
    svd_reduction_diag,
    diag_var_analysis,
    diag_std_analysis,
    dict_append_to_key,
    generate_key_dict,
)
from .eigenvalue_bounds import (
    get_eigenvalue_bounds,
    get_eigengap_lower_bound,
    get_angle_upper_bound_from_eigengap,
    get_angle_upper_bound,
    get_capacitance_condition,
    get_condition_bounds,
    get_condition_and_angles_bounds,
    get_condition_and_angles,
)

__all__ = [
    # SVD analysis
    "svd_reduction_diag",
    "diag_var_analysis",
    "diag_std_analysis",
    "dict_append_to_key",
    "generate_key_dict",
    # Eigenvalue bounds
    "get_eigenvalue_bounds",
    "get_eigengap_lower_bound",
    "get_angle_upper_bound_from_eigengap",
    "get_angle_upper_bound",
    "get_capacitance_condition",
    "get_condition_bounds",
    "get_condition_and_angles_bounds",
    "get_condition_and_angles",
]
