import numpy as np
import torch
from einops import einsum


def get_unit_vector(x: torch.Tensor) -> torch.Tensor:
    """Normalize vector to unit length.

    Args:
        x: Input vector tensor.

    Returns:
        Unit vector (detached).
    """
    detached_x = x.detach()
    return detached_x / detached_x.norm(dim=-1, keepdim=True)


def get_projected_vector(
    w: torch.Tensor, unit_vectors: list[torch.Tensor] | None
) -> torch.Tensor:
    """Project vector onto orthogonal complement of given unit vectors.

    Args:
        w: Vector to project.
        unit_vectors: List of unit vectors to project away from.

    Returns:
        Projected vector.
    """
    if unit_vectors:
        stacked_unit_vectors = torch.stack(unit_vectors)
        factors = einsum(w, stacked_unit_vectors, "... i, j ... i -> j ...")
        w = w - einsum(factors, stacked_unit_vectors, "j ..., j ... i -> ... i")
    return w


def gram_schmidt(
    x: torch.Tensor, return_projection_vectors: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply Gram-Schmidt orthogonalization to vectors.

    Args:
        x: Tensor of vectors with shape (..., n, d).
        return_projection_vectors: Whether to return projection vectors.

    Returns:
        Orthogonalized vectors, optionally with projection vectors.
    """
    orthogonal_x = []
    projection_vectors = []
    for w in torch.unbind(x, dim=-2):
        w = get_projected_vector(w, projection_vectors)
        orthogonal_x.append(w)
        projection_vectors.append(get_unit_vector(w))

    if return_projection_vectors:
        return torch.stack(orthogonal_x, dim=-2), torch.stack(projection_vectors)
    else:
        return torch.stack(orthogonal_x, dim=-2)


def svd_rotation(x: torch.Tensor) -> torch.Tensor:
    """Apply SVD-based rotation to vectors.

    Args:
        x: Input tensor of vectors.

    Returns:
        Rotated vectors (singular values times right singular vectors).
    """
    # pylint: disable=E1102
    # print("svd shape", x.shape)
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    return torch.unsqueeze(s, -1) * v


def fall_back_svd_rotation(x: torch.Tensor) -> torch.Tensor:
    """Apply SVD rotation with fallback to zeros on error.

    Args:
        x: Input tensor of vectors.

    Returns:
        Rotated vectors or zeros if SVD fails.
    """
    try:
        return svd_rotation(x)
    except RuntimeError:
        return torch.zeros_like(x)


postprocessing_dict = {
    "keep": lambda x: x,
    "detach": lambda x: x.detach(),
    "gram_schmidt": gram_schmidt,
    "svd_rotation": svd_rotation,
    "fall_back_svd_rotation": fall_back_svd_rotation,
    "fill_ones": lambda x: torch.ones_like(x),
    "fill_zeros": lambda x: torch.zeros_like(x),
}


def set_min_std(value: float) -> None:
    """Set minimum standard deviation/variance for diagonal covariance.

    Updates postprocessing_dict with functions that ensure minimum values.

    Args:
        value: Minimum standard deviation value.
    """

    def ensure_diag_std(x: torch.Tensor, min_std: float = value) -> torch.Tensor:
        return torch.exp(x * 0.5) + min_std

    def ensure_diag_var(
        x: torch.Tensor, min_var: float = value * value
    ) -> torch.Tensor:
        return torch.exp(x) + min_var

    postprocessing_dict.update(
        {
            "ensure_diag_std": ensure_diag_std,
            "ensure_diag_var": ensure_diag_var,
        }
    )


set_min_std(1e-2)

normalization_dict = {
    "independent": lambda x, factor, offset: x,
    "linear": lambda x, factor, offset: x * factor,
    "affine": lambda x, factor, offset: x * factor + offset,
    "square": lambda x, factor, offset: x * np.square(factor),
}


def epistemic_cov_factor(x: torch.Tensor) -> torch.Tensor:
    """Compute epistemic covariance factor from samples.

    Args:
        x: Sample tensor with shape (n_samples, ...).

    Returns:
        Epistemic covariance factor.
    """
    x = x - x.mean(dim=1, keepdim=True)
    x = x / (x.shape[1] - 1)
    return x


def aleatoric_cov_factor(x: torch.Tensor) -> torch.Tensor:
    """Compute aleatoric covariance factor from samples.

    Args:
        x: Sample tensor with shape (n_samples, ...).

    Returns:
        Aleatoric covariance factor.
    """
    return torch.concat(x / x.shape[1])


def expectation(x: torch.Tensor) -> torch.Tensor:
    """Compute expectation (mean) over first dimension.

    Args:
        x: Input tensor.

    Returns:
        Mean over first dimension.
    """
    return x.mean(dim=1)


sampling_dict = {
    "loc": "mean",
    "cov_factor": "var",
    "std": "std",
}

contribution_dict = {
    "loc": expectation,
    "aleatoric_cov_factor": aleatoric_cov_factor,
    "epistemic_cov_factor": epistemic_cov_factor,
    "aleatoric_std": expectation,
    # "svd_reduction": svd_reduction,
}
