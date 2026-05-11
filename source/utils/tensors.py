from __future__ import annotations

from typing import Any, Callable, Generator

import einops
import numpy as np
import re
import torch


def shaped_svd_rotation(x: torch.Tensor, batch_dimensions: int = 1) -> torch.Tensor:
    """Rotate tensor using SVD while preserving shape structure.

    Performs SVD on flattened data dimensions and rotates to align with
    singular vectors, preserving the original tensor shape.

    Args:
        x: Input tensor with shape (*batch_shape, rank, *data_shape).
        batch_dimensions: Number of leading dimensions treated as batch.

    Returns:
        Rotated tensor with same shape as input.
    """
    batch_shape, (rank,), data_shape = np.split(
        x.shape, [batch_dimensions, batch_dimensions + 1]
    )

    flat_x = rearrange(x, "*b r *x -> *b r (*x)", b=batch_shape, r=rank, x=data_shape)

    _, s, v = torch.linalg.svd(flat_x, full_matrices=False)
    rotated_x = torch.unsqueeze(s, -1) * v
    reshaped = rearrange(
        rotated_x, "*b r (*x) -> *b r *x", b=batch_shape, r=rank, x=data_shape
    )
    return reshaped


def shaped_svd(
    x: torch.Tensor, batch_dimensions: int = 1
) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], torch.Tensor]:
    """Perform SVD on a tensor with shape (*batch_shape, rank, *data_shape)."""

    if isinstance(x, list):
        assert batch_dimensions >= 1
        reshaped_v, s = zip(
            *[shaped_svd(x_i, batch_dimensions - 1) for x_i in x], strict=True
        )

        return reshaped_v, torch.stack(s, dim=0)

    batch_shape, (rank,), data_shape = np.split(
        x.shape, [batch_dimensions, batch_dimensions + 1]
    )
    flat_x = rearrange(x, "*b r *x -> *b r (*x)", b=batch_shape, r=rank, x=data_shape)
    _, s, v = torch.linalg.svd(flat_x, full_matrices=False)

    positive_v = v * torch.where(v.mean(-1, keepdim=True) > 0, 1, -1)

    reshaped_v = rearrange(
        positive_v, "*b r (*x) -> *b r *x", b=batch_shape, r=rank, x=data_shape
    )

    return reshaped_v, s


def unpack(
    tensor: torch.Tensor, packed_shapes: dict[str, tuple[int, ...]], pattern: str
) -> tuple[torch.Tensor, ...]:
    """Unpack tensor using einops with support for ellipsis.

    Extended version of einops.unpack that handles ellipsis (...) in patterns
    by automatically expanding to match tensor dimensions.

    Args:
        tensor: Input tensor to unpack.
        packed_shapes: Dictionary mapping axis names to their shapes.
        pattern: Einops pattern string, may contain "..." for automatic expansion.

    Returns:
        Tuple of unpacked tensors.

    Raises:
        einops.EinopsError: If tensor dimensions don't match pattern.
    """
    tensor.ndim
    pattern_parts = pattern.split(" ")

    if "..." in pattern_parts:
        index = pattern_parts.index("...")
        num_extra = tensor.ndim - (len(pattern_parts) - 1)

        if num_extra < 0:
            raise einops.EinopsError(
                f"unpack(..., {pattern}) received input of wrong dim with shape {tensor.shape}"
            )

        extra_axes = [f"extra_dim_{i}" for i in range(num_extra)]
        pattern_parts = pattern_parts[:index] + extra_axes + pattern_parts[index + 1 :]
        pattern = " ".join(pattern_parts)
    return einops.unpack(tensor, packed_shapes, pattern)


def rearrange(tensor: torch.Tensor, pattern: str, **kwargs: Any) -> torch.Tensor:
    """Extended einops.rearrange function supporting starred variables.

    Supports inner complex shapes with starred variables like (*x), *y.
    Starred variables must be provided in kwargs with their shape definitions.

    Args:
        tensor: Input tensor to rearrange.
        pattern: Einops pattern with starred variables (*x), *y, etc.
        **kwargs: Shape definitions for starred variables, e.g., x=(4,3), y=(5,-1).

    Returns:
        Rearranged tensor.

    Raises:
        ValueError: If starred variables are missing shape definitions or
            if grouped starred variables have more than one -1 dimension.
    """
    lhs_pattern = pattern.split("->")[0].strip()

    # Regex matches starred variables with or without parentheses
    star_pattern = r"\(\*(\w+)\)|\*(\w+)"
    matches = re.findall(star_pattern, lhs_pattern)

    # Gather all starred variable names and those with parentheses (groups)
    starred_vars = {left or right for left, right in matches}
    grouped_starred_vars = {left for left, _ in matches if left}

    # Check all starred variables have a provided shape
    missing_shapes = starred_vars - set(kwargs.keys())
    if missing_shapes:
        raise ValueError(
            f"Missing shape definitions for starred variables: {missing_shapes}"
        )

    new_kwargs = dict(kwargs)
    transformed_pattern = pattern

    for var_name in starred_vars:
        shape = kwargs[var_name]

        # Ensure shape is a tuple, even for single integers
        if isinstance(shape, (int, np.integer)):
            shape = (shape,)

        # Map each dimension to a unique new axis name
        expanded_axes = {f"new_{var_name}_{i}": s for i, s in enumerate(shape)}
        # Filter out flexible dims marked -1 (to be inferred)
        explicit_dims = {k: v for k, v in expanded_axes.items() if v != -1}
        shape_str = " ".join(expanded_axes.keys())

        # Count how many flexible dims (-1) in current starred variable
        num_inferable_dims = len(expanded_axes) - len(explicit_dims)

        # Only one inferable (-1) dimension allowed for grouped (parenthesized) starred vars
        if num_inferable_dims > 1 and var_name in grouped_starred_vars:
            raise ValueError(
                f"Starred variable '{var_name}' with parentheses can have at most one dimension as -1."
            )

        # Replace occurrences of (*var) and *var in pattern with expanded axis names
        transformed_pattern = re.sub(
            f"\\(\\*{var_name}\\)", f"({shape_str})", transformed_pattern
        )
        transformed_pattern = re.sub(f"\\*{var_name}", shape_str, transformed_pattern)

        # Update new_kwargs to only include explicit (non-flexible) dims for einops.rearrange call
        new_kwargs.pop(var_name)
        new_kwargs.update(explicit_dims)

    return einops.rearrange(tensor, transformed_pattern, **new_kwargs)


def rearrange_tree(tree: Any, pattern: str, **kwargs: Any) -> Any:
    """Recursively rearrange tensors in nested data structures.

    Applies rearrange operation to all tensors in a nested structure
    (dicts, lists, tuples), preserving the structure.

    Args:
        tree: Nested data structure containing tensors.
        pattern: Einops pattern string.
        **kwargs: Shape definitions for starred variables in pattern.

    Returns:
        Data structure with same structure as input, with tensors rearranged.
    """
    if torch.is_tensor(tree):
        return rearrange(tree, pattern, **kwargs)
    elif isinstance(tree, dict):
        return {
            key: rearrange_tree(value, pattern, **kwargs) for key, value in tree.items()
        }
    elif isinstance(tree, (list, tuple)):
        return type(tree)(rearrange_tree(value, pattern, **kwargs) for value in tree)
    else:
        return tree


def tree_flatten(tree: Any) -> list[torch.Tensor]:
    """Flatten nested data structure into list of tensors.

    Recursively extracts all tensors from nested structures (dicts, lists,
    tuples) into a flat list. Dictionary keys are sorted.

    Args:
        tree: Nested data structure containing tensors.

    Returns:
        List of all tensors found in the structure.
    """
    if torch.is_tensor(tree):
        return [tree]
    elif isinstance(tree, dict):
        flat_list = []
        for key in sorted(tree.keys()):
            flat_list.extend(tree_flatten(tree[key]))
        return flat_list
    elif isinstance(tree, (list, tuple)):
        flat_list = []
        for item in tree:
            flat_list.extend(tree_flatten(item))
        return flat_list
    else:
        return []


def tree_map(func: Callable[..., Any], tree: Any) -> Any:
    """Map a function over a nested data structure.

    Recursively applies a function to all tensors in a nested structure
    (dicts, lists, tuples), preserving the structure.
    """
    if torch.is_tensor(tree):
        return func(tree)
    elif isinstance(tree, dict):
        return {key: tree_map(func, value) for key, value in tree.items()}
    elif isinstance(tree, (list, tuple)):
        return type(tree)(tree_map(func, item) for item in tree)
    else:
        return tree


def tree_zip(*trees: Any) -> Any:
    """Zip nested data structures.

    Zip nested data structures (dicts, lists, tuples) together, preserving the structure.
    """
    if all(torch.is_tensor(tree) for tree in trees):
        return tuple(trees)
    elif all(isinstance(tree, dict) for tree in trees):
        return {
            key: tree_zip(*[tree[key] for tree in trees]) for key in trees[0].keys()
        }
    elif all(isinstance(tree, (list, tuple)) for tree in trees):
        return type(trees[0])(
            tree_zip(*[tree[i] for tree in trees]) for i in range(len(trees[0]))
        )
    else:
        return trees


def fix_tree(
    trees: list[Any] | tuple[Any, ...],
    ignore_short: bool = False,
    fill_missing: Any = None,
) -> list[Any] | tuple[Any, ...]:
    """Fix a tree by filling missing values.

    Args:
        trees: Tree to fix.
        ignore_short: Whether to ignore short trees.
        fill_missing: Value to fill missing values with.
    """
    if not any(tree is None for tree in trees):
        return trees
    if ignore_short:
        trees = [tree for tree in trees if tree is not None]
    elif fill_missing is None:
        raise ValueError("fill_missing is None and ignore_short is False")
    else:
        first_fine = next(iter(tree for tree in trees if tree is not None))

        def dummy_func(x: Any) -> Any:
            if isinstance(x, torch.Tensor):
                return torch.full_like(x, fill_missing)
            else:
                return np.full_like(x, fill_missing)

        dummy_tree = tree_map(dummy_func, first_fine)

        return [dummy_tree if tree is None else tree for tree in trees]


def tree_cat(
    trees: Any,
    dim: int = 0,
    ignore_short: bool = False,
    keep_numpy: bool = False,
    ignore_shape: bool = False,
    fill_missing: Any | None = None,
) -> Any:
    """Cat nested data structures.

    Cat nested data structures (dicts, lists, tuples) together, preserving the structure.
    """

    if isinstance(trees, Generator):
        trees = list(trees)

    if trees is None or len(trees) == 0 or all(tree is None for tree in trees):
        return None
    trees = fix_tree(trees, ignore_short, fill_missing)
    if (
        ignore_shape
        and any(isinstance(tree, (torch.Tensor, np.ndarray)) for tree in trees)
        and len({tree.shape for tree in trees}) > 1
        and all(len(tree) == 1 for tree in trees)
    ):
        return [tree.squeeze(0) for tree in trees]

    if any(isinstance(tree, torch.Tensor) for tree in trees):
        return torch.cat(trees, dim=dim)
    elif keep_numpy and any(isinstance(tree, np.ndarray) for tree in trees):
        return np.concatenate(trees, axis=dim)
    elif isinstance(trees[0], dict):
        return {
            key: tree_cat(
                [tree.get(key) for tree in trees],
                dim=dim,
                ignore_short=ignore_short,
                ignore_shape=ignore_shape,
                fill_missing=fill_missing,
            )
            for key in trees[0].keys()
        }
    elif isinstance(trees[0], (list, tuple)):
        tree_type = type(trees[0])
        return tree_type(
            tree_cat(
                [tree[i] for tree in trees],
                dim=dim,
                ignore_short=ignore_short,
                ignore_shape=ignore_shape,
                fill_missing=fill_missing,
            )
            for i in range(len(trees[0]))
        )
    else:
        raise ValueError(f"Unsupported tree type: {type(trees)}")


def tree_map_any(func: Callable[..., Any], tree: Any) -> Any:
    """Map a function over a nested data structure.

    Recursively applies a function to all tensors in a nested structure
    (dicts, lists, tuples), preserving the structure.
    """
    if torch.is_tensor(tree):
        return bool(func(tree))
    elif isinstance(tree, dict):
        return any(tree_map_any(func, value) for value in tree.values())
    elif isinstance(tree, (list, tuple)):
        return any(tree_map_any(func, item) for item in tree)
    else:
        return False


def tree_map_all(func: Callable[..., Any], tree: Any) -> Any:
    """Map a function over a nested data structure.

    Recursively applies a function to all tensors in a nested structure
    (dicts, lists, tuples), preserving the structure.
    """
    if torch.is_tensor(tree):
        return bool(func(tree))
    elif isinstance(tree, dict):
        return all(tree_map_all(func, value) for value in tree.values())
    elif isinstance(tree, (list, tuple)):
        return all(tree_map_all(func, item) for item in tree)
    else:
        return True


def tree_stack(*trees: Any, dim: int = 0) -> Any:
    """Stack nested data structures.

    Stack nested data structures (dicts, lists, tuples) together, preserving the structure.
    """
    if all(torch.is_tensor(tree) for tree in trees):
        return torch.stack(trees, dim=dim)
    elif all(isinstance(tree, dict) for tree in trees):
        return {
            key: tree_stack(*[tree[key] for tree in trees], dim=dim)
            for key in trees[0].keys()
        }
    elif all(isinstance(tree, (list, tuple)) for tree in trees):
        return type(trees[0])(
            tree_stack(*[tree[i] for tree in trees], dim=dim)
            for i in range(len(trees[0]))
        )
    else:
        return trees


def tree_first_level(tree: Any) -> torch.Tensor:
    """Get the first level of a nested data structure.

    Returns:
        First level of the nested data structure.
    """
    if torch.is_tensor(tree):
        return tree
    elif isinstance(tree, dict):
        return next(iter(tree_first_level(value) for value in tree.values()))
    elif isinstance(tree, (list, tuple)):
        return next(iter(tree_first_level(item) for item in tree))
    else:
        return None


def move_to_device(
    data: Any,
    device: str | torch.device | None = None,
    detach: bool = True,
    keep_numpy: bool = False,
) -> Any:
    """Move data structure to device, handling nested structures.

    Recursively moves tensors in dicts, lists, and tuples to specified device.

    Args:
        data: Data structure containing tensors.
        device: Target device.
        detach: Whether to detach tensors before moving.

    Returns:
        Data structure with same structure, tensors moved to device.
    """
    if torch.is_tensor(data):

        if detach:
            data = data.detach()

        if device is None:
            return data

        return data.to(device)

    if isinstance(data, np.ndarray):
        if keep_numpy:
            return data
        else:
            return torch.from_numpy(data).to(device)
    elif isinstance(data, dict):
        return {
            key: move_to_device(value, device, detach) for key, value in data.items()
        }
    elif isinstance(data, (list, tuple)):
        return type(data)(move_to_device(v, device) for v in data)
    else:
        return data
