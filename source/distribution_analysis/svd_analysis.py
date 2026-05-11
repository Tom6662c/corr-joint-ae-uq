import torch

from ..utils import rearrange


def svd_reduction_diag(
    x: torch.Tensor,
    num_keep_list: list[int] | None = None,
    prefix: str = "",
    postfix: str = "",
    rotate_all: bool = False,
) -> tuple[
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    torch.Tensor | None,
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    """Perform SVD reduction and diagonal analysis on input tensor.

    Performs singular value decomposition on the input tensor and computes
    various statistics including eigenvalues, trace, log determinant, and
    optionally keeps a reduced set of singular vectors.

    Args:
        x: Input tensor with shape (batch_size, rank, *data_shape).
        num_keep_list: List of ranks to keep for reduced representations.
            If None and rotate_all=False, only eigenvalues are computed.
        prefix: Prefix string for output dictionary keys.
        postfix: Postfix string for output dictionary keys.
        rotate_all: If True, automatically includes full rank in num_keep_list.

    Returns:
        Tuple containing:
            - Dictionary mapping num_keep to (vectors_keep, eigenvalues_keep, diag_remove)
            - all_vectors_keep tensor or None if num_keep_list is empty
            - Analysis dictionary with statistics (max, min, log_determinant, trace, etc.)
            - Dictionary with eigenvalues tensor
    """
    batch_size, rank, *data_shape = x.shape
    d_shape = (batch_size, *data_shape)

    if rotate_all:
        if num_keep_list is None:
            num_keep_list = [rank]
        else:
            num_keep_list = [*num_keep_list, rank]

    if num_keep_list:
        u, s, v = torch.linalg.svd(x.flatten(2), full_matrices=False)
    else:
        s = torch.linalg.svdvals(x.flatten(2))
        num_keep_list = ()

    eigenvalues = torch.square(s)

    log_determinant = torch.sum(torch.log(eigenvalues), dim=1)
    orig_trace = torch.sum(eigenvalues, dim=1)
    orig_max = torch.max(eigenvalues, dim=1).values
    orig_min = torch.min(eigenvalues, dim=1).values

    num_keep_dict = {}

    analysis_dict = {
        "max": orig_max,
        "min": orig_min,
        "log_determinant": log_determinant,
        "trace": orig_trace,
    }

    if num_keep_list:
        max_keep = min(max(num_keep_list), s.shape[1])
        s_keep = s[:, :max_keep]
        v_keep = v[:, :max_keep]
        flat_keep = torch.unsqueeze(s_keep, -1) * v_keep
        all_vectors_keep = rearrange(
            flat_keep, "b r (*x) -> b r *x", b=batch_size, r=max_keep, x=data_shape
        )
    else:
        all_vectors_keep = None

    for num_keep in num_keep_list:
        s_keep = s[:, :num_keep]
        eigenvalues_keep = eigenvalues[:, :num_keep]
        s_remove = s[:, num_keep:]
        eigenvalues_remove = eigenvalues[:, num_keep:]
        v_remove = v[:, num_keep:]

        flat_remove = torch.sum(
            torch.square(torch.unsqueeze(s_remove, -1) * v_remove), dim=-2
        )

        vectors_keep = all_vectors_keep[:, :num_keep]

        # print(keep.shape, remove.shape, v_keep.shape, v_remove.shape)

        diag_remove = flat_remove.reshape(d_shape)

        portion_kept = torch.sum(torch.square(s_keep), dim=1) / torch.sum(
            torch.square(s), dim=1
        )

        keep_trace = torch.sum(eigenvalues_keep, dim=1)
        remove_trace = torch.sum(eigenvalues_remove, dim=1)
        keep_min = torch.min(eigenvalues_keep, dim=1).values
        remove_max = (
            torch.max(eigenvalues_remove, dim=1).values
            if s_remove.shape[1] > 0
            else torch.zeros_like(keep_min)
        )
        log_determinant = torch.sum(torch.log(eigenvalues_keep), dim=1)

        num_keep_dict[num_keep] = (vectors_keep, eigenvalues_keep, diag_remove)

        inner_analysis_dict = {
            "remove_max": remove_max,
            "remove_trace": remove_trace,
            "portion_kept": portion_kept,
            "min": keep_min,
            "max": orig_max,
            "log_determinant": log_determinant,
            "trace": keep_trace,
        }

        analysis_dict.update(
            dict_append_to_key(inner_analysis_dict, prefix=f"svd{num_keep:03}")
        )

    return (
        num_keep_dict,
        all_vectors_keep,
        dict_append_to_key(analysis_dict, prefix, postfix),
        generate_key_dict(eigenvalues, prefix, postfix),
    )


def diag_var_analysis(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    prefix: str = "",
    postfix: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Analyze diagonal variance tensor.

    Computes statistics (max, min, trace, log_determinant) on a diagonal
    variance tensor, optionally masked.

    Args:
        x: Input tensor with diagonal variance values.
        mask: Optional boolean mask tensor to select specific elements.
        prefix: Prefix string for output dictionary keys.
        postfix: Postfix string for output dictionary keys.

    Returns:
        Tuple containing:
            - Analysis dictionary with statistics (max, min, log_determinant, trace)
            - Dictionary with sorted values tensor
    """
    rectangular = True
    if mask is None:
        s = x.flatten(1)
    elif mask.ndim < x.ndim:
        s = x[..., mask]
    else:
        s = x.flatten(1)
        flat_mask = mask.flatten(1)
        rectangular = False

    if rectangular:
        sorted_s = torch.sort(s, dim=1, descending=True).values
        min_s = sorted_s[:, -1]
        max_s = sorted_s[:, 0]

        assert torch.equal(min_s, s.min(dim=1).values), (
            min_s.cpu().numpy(),
            s.min(dim=1).values.cpu().numpy(),
        )
        assert torch.equal(max_s, s.max(dim=1).values), (
            max_s.cpu().numpy(),
            s.max(dim=1).values.cpu().numpy(),
        )
        trace = s.sum(dim=1)
        log_determinant = torch.sum(torch.log(s), dim=1)

    else:
        zeros_s = torch.where(flat_mask, s, s.new_zeros(()))
        ones_s = torch.where(flat_mask, s, s.new_ones(()))
        sorted_s = torch.sort(zeros_s, dim=1, descending=True).values
        last_valid = flat_mask.sum(dim=1)
        min_s = sorted_s[:, last_valid - 1]
        max_s = sorted_s[:, 0]
        trace = zeros_s.sum(dim=1)
        log_determinant = torch.sum(torch.log(ones_s), dim=1)

    analysis_dict = {
        "max": max_s,
        "min": min_s,
        "log_determinant": log_determinant,
        "trace": trace,
    }

    return (
        dict_append_to_key(analysis_dict, prefix, postfix),
        generate_key_dict(sorted_s, prefix, postfix),
    )


def diag_std_analysis(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    prefix: str = "",
    postfix: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Analyze diagonal standard deviation tensor.

    Computes statistics on squared values (eigenvalues) of a diagonal
    standard deviation tensor, optionally masked.

    Args:
        x: Input tensor with diagonal standard deviation values.
        mask: Optional boolean mask tensor to select specific elements.
        prefix: Prefix string for output dictionary keys.
        postfix: Postfix string for output dictionary keys.

    Returns:
        Tuple containing:
            - Eigenvalues dictionary with statistics (max, min, log_determinant, trace)
            - Dictionary with eigenvalues tensor
    """
    rectangular = True
    if mask is None:
        s = x.flatten(1)
    elif mask.ndim < x.ndim:
        s = x[..., mask]
    else:
        s = x.flatten(1)
        flat_mask = mask.flatten(1)
        rectangular = False

    if rectangular:
        sorted_s = torch.sort(s, dim=1, descending=True).values
        eigenvalues = torch.square(sorted_s)
        min_s = eigenvalues[:, -1]
        max_s = eigenvalues[:, 0]

        assert torch.equal(min_s, torch.square(s.min(dim=1).values))
        assert torch.equal(max_s, torch.square(s.max(dim=1).values))

        trace = eigenvalues.sum(dim=1)
        log_determinant = torch.sum(torch.log(eigenvalues), dim=1)
    else:
        eigenvalues = torch.square(s)
        zeros_eigenvalues = torch.where(flat_mask, eigenvalues, s.new_zeros(()))
        ones_eigenvalues = torch.where(flat_mask, eigenvalues, s.new_ones(()))
        sorted_eigenvalues = torch.sort(
            zeros_eigenvalues, dim=1, descending=True
        ).values
        last_valid = flat_mask.sum(dim=1)
        min_s = sorted_eigenvalues[:, last_valid - 1]
        max_s = sorted_eigenvalues[:, 0]
        trace = zeros_eigenvalues.sum(dim=1)
        log_determinant = torch.sum(torch.log(ones_eigenvalues), dim=1)

    eigenvalues_dict = {
        "max": max_s,
        "min": min_s,
        "log_determinant": log_determinant,
        "trace": trace,
    }

    return (
        dict_append_to_key(eigenvalues_dict, prefix, postfix),
        generate_key_dict(eigenvalues, prefix, postfix),
    )


def dict_append_to_key(
    dictionary: dict[str, torch.Tensor], prefix: str = "", postfix: str = ""
) -> dict[str, torch.Tensor]:
    """Append prefix and postfix to dictionary keys.

    Args:
        dictionary: Input dictionary with string keys and tensor values.
        prefix: Prefix string to prepend to keys.
        postfix: Postfix string to append to keys.

    Returns:
        Dictionary with modified keys (prefix_key_postfix format).
    """
    prefix_separator = "_" if prefix else ""
    postfix_separator = "_" if postfix else ""
    return {
        f"{prefix}{prefix_separator}{key}{postfix_separator}{postfix}": value
        for key, value in dictionary.items()
    }


def generate_key_dict(
    value: torch.Tensor, prefix: str = "", postfix: str = ""
) -> dict[str, torch.Tensor]:
    """Generate dictionary with single key-value pair.

    Args:
        value: Tensor value to store.
        prefix: Prefix string for the key.
        postfix: Postfix string for the key.

    Returns:
        Dictionary with single entry: {f"{prefix}_{postfix}": value} or
        {f"{prefix}{postfix}": value} if only one is provided.
    """
    separator = "_" if prefix and postfix else ""
    return {f"{prefix}{separator}{postfix}": value}
