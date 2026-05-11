from typing import Any
import torch


def get_eigenvalue_bounds(
    lr_eigenvalues: torch.Tensor, diag_eigenvalues: torch.Tensor
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Compute eigenvalue bounds for low-rank plus diagonal matrix.

    Computes bounds on eigenvalues of a matrix that is the sum of a low-rank
    matrix and a diagonal matrix, using Weyl's inequality.

    Args:
        lr_eigenvalues: Eigenvalues of the low-rank component, sorted descending.
        diag_eigenvalues: Diagonal elements, sorted descending.

    Returns:
        Tuple containing three pairs of (lower_bound, upper_bound):
            - Joint bounds for eigenvalues at each rank position
            - Bounds for the (rank+1)-th eigenvalue
            - Bounds for the minimum eigenvalue
    """

    diag_max = diag_eigenvalues[..., 0]
    diag_min = diag_eigenvalues[..., -1]
    assert torch.all(diag_max >= diag_min)

    joint_r_lower_bound = lr_eigenvalues + diag_min.unsqueeze(-1)
    joint_r_upper_bound = lr_eigenvalues + diag_max.unsqueeze(-1)

    boundary_case = lr_eigenvalues.shape[-1] >= diag_eigenvalues.shape[-1]
    rp1_lower_bound = (
        diag_min if boundary_case else diag_eigenvalues[..., lr_eigenvalues.shape[-1]]
    )
    rp1_upper_bound = diag_max

    min_lower_bound = diag_min
    min_upper_bound = (
        diag_max
        if boundary_case
        else diag_eigenvalues[..., -1 - lr_eigenvalues.shape[-1]]
    )

    return (
        (joint_r_lower_bound, joint_r_upper_bound),
        (rp1_lower_bound, rp1_upper_bound),
        (min_lower_bound, min_upper_bound),
    )


def get_eigengap_lower_bound(
    lr_eigenvalues: torch.Tensor,
    joint_r_lower_bound: torch.Tensor,
    joint_r_upper_bound: torch.Tensor,
    rp1_upper_bound: torch.Tensor,
) -> torch.Tensor:
    """Compute lower bound on eigengaps.

    Computes lower bounds on the gaps between consecutive eigenvalues
    using eigenvalue bounds.

    Args:
        lr_eigenvalues: Eigenvalues of the low-rank component.
        joint_r_lower_bound: Lower bounds for joint eigenvalues at each rank.
        joint_r_upper_bound: Upper bounds for joint eigenvalues at each rank.
        rp1_upper_bound: Upper bound for the (rank+1)-th eigenvalue.

    Returns:
        Tensor with lower bounds on eigengaps.
    """
    # (
    #     (joint_r_lower_bound, joint_r_upper_bound),
    #     (rp1_lower_bound, rp1_upper_bound),
    #     (min_lower_bound, min_upper_bound),
    # ) = get_eigenvalue_bounds(lr_eigenvalues, diag_eigenvalues)

    eigengap_lower_bound_m1 = lr_eigenvalues - torch.cat(
        (joint_r_upper_bound[..., 1:], rp1_upper_bound[..., None]), -1
    )
    eigengap_lower_bound_p1 = (
        torch.cat(
            (
                torch.full_like(joint_r_lower_bound[..., :1], torch.inf),
                joint_r_lower_bound[..., :-1],
            ),
            -1,
        )
        - lr_eigenvalues
    )

    eigengap_lower_bound = torch.min(eigengap_lower_bound_m1, eigengap_lower_bound_p1)

    return eigengap_lower_bound


def get_angle_upper_bound_from_eigengap(
    eigengap_lower_bound: torch.Tensor, diag_eigenvalues: torch.Tensor
) -> torch.Tensor:
    """Compute upper bound on angles from eigengap lower bound.

    Uses the eigengap lower bound to compute an upper bound on the angle
    between eigenvectors of the low-rank component and the full matrix.

    Args:
        eigengap_lower_bound: Lower bounds on eigengaps.
        diag_eigenvalues: Diagonal eigenvalues (sorted descending).

    Returns:
        Tensor with upper bounds on angles (in radians, clamped to π/2).
    """
    angle_upper_bound = torch.where(
        eigengap_lower_bound > 0,
        torch.asin(diag_eigenvalues[..., :1] / eigengap_lower_bound),
        torch.pi / 2,
    )

    return torch.nan_to_num(angle_upper_bound, nan=torch.pi / 2)


def get_angle_upper_bound(
    lr_eigenvalues: torch.Tensor,
    diag_eigenvalues: torch.Tensor,
    joint_r_lower_bound: torch.Tensor,
    joint_r_upper_bound: torch.Tensor,
    rp1_upper_bound: torch.Tensor,
) -> torch.Tensor:
    """Compute upper bound on angles between eigenvectors.

    Computes upper bounds on angles between eigenvectors of the low-rank
    component and eigenvectors of the full (low-rank + diagonal) matrix.

    Args:
        lr_eigenvalues: Eigenvalues of the low-rank component.
        diag_eigenvalues: Diagonal eigenvalues (sorted descending).
        joint_r_lower_bound: Lower bounds for joint eigenvalues.
        joint_r_upper_bound: Upper bounds for joint eigenvalues.
        rp1_upper_bound: Upper bound for the (rank+1)-th eigenvalue.

    Returns:
        Tensor with upper bounds on angles (in radians).
    """
    eigengap_lower_bound = get_eigengap_lower_bound(
        lr_eigenvalues, joint_r_lower_bound, joint_r_upper_bound, rp1_upper_bound
    )

    return get_angle_upper_bound_from_eigengap(eigengap_lower_bound, diag_eigenvalues)


def get_capacitance_condition(lr: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Compute condition number of capacitance matrix.

    Computes the condition number of the capacitance matrix K = I + W^T D^{-1} W
    where W is the low-rank factor and D is the diagonal.

    Args:
        lr: Low-rank factor tensor with shape (..., rank, features).
        d: Diagonal tensor with shape (..., features).

    Returns:
        Tensor with condition numbers (2-norm) of capacitance matrices.
    """
    W = torch.moveaxis(lr.flatten(2), 1, 2)
    D = d.flatten(1)
    m = W.size(-1)
    Wt_Dinv = W.mT / D.unsqueeze(-2)
    K = torch.matmul(Wt_Dinv, W).contiguous()
    K.view(-1, m * m)[:, :: m + 1] += 1  # add identity matrix to K
    cond = torch.linalg.cond(K, p=2)
    return cond


def get_condition_bounds(
    joint_r_lower_bound: torch.Tensor,
    joint_r_upper_bound: torch.Tensor,
    min_lower_bound: torch.Tensor,
    min_upper_bound: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bounds on condition number.

    Computes lower and upper bounds on the condition number (max/min eigenvalue)
    of a matrix using eigenvalue bounds.

    Args:
        joint_r_lower_bound: Lower bound on maximum eigenvalue.
        joint_r_upper_bound: Upper bound on maximum eigenvalue.
        min_lower_bound: Lower bound on minimum eigenvalue.
        min_upper_bound: Upper bound on minimum eigenvalue.

    Returns:
        Tuple of (condition_lower_bound, condition_upper_bound).
    """
    max_lower_bound = joint_r_lower_bound[..., 0]
    max_upper_bound = joint_r_upper_bound[..., 0]

    condition_lower_bound = max_lower_bound / min_upper_bound
    condition_upper_bound = max_upper_bound / min_lower_bound

    return condition_lower_bound, condition_upper_bound


def get_condition_and_angles_bounds(
    lr_eigenvalues: torch.Tensor, diag_eigenvalues: torch.Tensor
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Compute condition number and angle bounds.

    Computes bounds on condition numbers, eigengaps, angles, and min/max
    eigenvalues for a low-rank plus diagonal matrix.

    Args:
        lr_eigenvalues: Eigenvalues of the low-rank component (sorted descending).
        diag_eigenvalues: Diagonal eigenvalues (sorted descending).

    Returns:
        Tuple containing:
            - (condition_lower_bound, condition_upper_bound)
            - eigengap_lower_bound
            - angle_upper_bound
            - (min_lower_bound, min_upper_bound)
            - (max_lower_bound, max_upper_bound)
    """
    (
        (joint_r_lower_bound, joint_r_upper_bound),
        (rp1_lower_bound, rp1_upper_bound),
        (min_lower_bound, min_upper_bound),
    ) = get_eigenvalue_bounds(lr_eigenvalues, diag_eigenvalues)

    max_lower_bound = joint_r_lower_bound[..., 0]
    max_upper_bound = joint_r_upper_bound[..., 0]

    eigengap_lower_bound = get_eigengap_lower_bound(
        lr_eigenvalues, joint_r_lower_bound, joint_r_upper_bound, rp1_upper_bound
    )

    angle_upper_bound = get_angle_upper_bound_from_eigengap(
        eigengap_lower_bound, diag_eigenvalues
    )

    condition_lower_bound, condition_upper_bound = get_condition_bounds(
        joint_r_lower_bound, joint_r_upper_bound, min_lower_bound, min_upper_bound
    )

    return (
        (condition_lower_bound, condition_upper_bound),
        eigengap_lower_bound,
        angle_upper_bound,
        (min_lower_bound, min_upper_bound),
        (max_lower_bound, max_upper_bound),
    )


def get_condition_and_angles(
    parameters: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mask: torch.Tensor | None = None,
    parameterset_description: Any | None = None,
    calc_condition: bool = True,
    calc_angles: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute condition number and angles for low-rank plus diagonal covariance.

    Computes the condition number and angles between eigenvectors of the
    low-rank component and the full covariance matrix.

    Args:
        parameters: Tuple of (mean, low_rank_factor, diagonal) tensors.
        mask: Optional boolean mask to select specific elements.
        parameterset_description: Optional parameter set description object
            with flat_event_shape method.
        calc_condition: Whether to compute condition number.
        calc_angles: Whether to compute angles.
        device: Optional device to move tensors to for computation.
        dtype: Optional dtype to cast tensors to for computation.

    Returns:
        Tuple of (condition, angles) where each may be None if not computed.
    """
    m, lr, d = parameters
    if mask is not None:
        lr = lr[..., mask]
        d = d[..., mask]
        assert lr.ndim == 3
        assert d.ndim == 2
    if parameterset_description is None:
        flat_lr = lr.flatten(2)
        flat_d = d.flatten(1)
    else:
        flat_lr = parameterset_description.flat_event_shape(lr)
        flat_d = parameterset_description.flat_event_shape(d)

    if device is not None:
        flat_lr = flat_lr.to(device)
        flat_d = flat_d.to(device)
    if dtype is not None:
        flat_lr = flat_lr.to(dtype)
        flat_d = flat_d.to(dtype)

    cov = torch.bmm(flat_lr.mT, flat_lr) + torch.diag_embed(flat_d)
    if calc_angles:
        u, s, v = torch.linalg.svd(flat_lr, full_matrices=False)
        eigval_raw, eigvec_raw = torch.linalg.eigh(cov)
        eigvec = torch.flip(eigvec_raw[..., -flat_lr.shape[-2] :], (-1,))
        matrix = torch.bmm(v, eigvec)
        angle_matrix = torch.nan_to_num(
            torch.acos(torch.abs(matrix)), nan=0.5 * torch.pi
        )
        angles = torch.diagonal(angle_matrix, dim1=-2, dim2=-1)

        if device is not None or dtype is not None:
            angles = angles.to(device=lr.device, dtype=lr.dtype)

    else:
        angles = None
    if calc_condition:
        condition = torch.linalg.cond(cov)

        if device is not None or dtype is not None:
            condition = condition.to(device=lr.device, dtype=lr.dtype)
    else:
        condition = None
    return condition, angles
