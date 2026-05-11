from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class StatusMessages:
    """Manages status messages displayed via tqdm progress bars.

    Allows updating status messages for multiple fields that are displayed
    as progress bar descriptions.
    """

    def __init__(self, fields: list[str], initial_msg: str = "--({field})--"):
        """Initialize status messages manager.

        Args:
            fields: List of field names to track.
            initial_msg: Template string for initial messages. Should contain
                "{field}" placeholder.
        """
        import tqdm.auto as tqdm

        self.fields = fields
        self.msgs = {field: initial_msg.format(field=field) for field in self.fields}
        self.handles = {
            field: tqdm.tqdm([], desc=self.msgs[field], bar_format="{desc}")
            for field in self.fields
        }

    def set(self, field: str, msg: str) -> None:
        """Set status message for a field.

        Args:
            field: Field name to update.
            msg: New message to display.
        """
        self.msgs[field] = msg
        self.handles[field].set_description_str(msg)


class LoopLoader:
    """DataLoader wrapper that loops for a fixed number of steps or epochs.

    Iterates through a DataLoader for a specified number of steps or epochs,
    restarting from the beginning if needed.
    """

    def __init__(
        self,
        dataloader: torch.utils.data.DataLoader[Any],
        n_steps: int | None = None,
        n_epochs: int | None = None,
    ):
        """Initialize loop loader.

        Args:
            dataloader: PyTorch DataLoader to wrap.
            n_steps: Number of steps to iterate. If None, computed from n_epochs.
            n_epochs: Number of epochs to iterate. If None, n_steps must be provided.

        Raises:
            Exception: If both n_steps and n_epochs are None.
        """
        if n_epochs is not None:
            if n_steps is None:
                n_steps = n_epochs * len(dataloader)
            else:
                n_steps = min(n_steps, n_epochs * len(dataloader))
        if n_steps is None:
            raise Exception('Either "n_steps" or "n_epochs" must be provided.')

        self.dataloader = dataloader
        self._n = n_steps

    def __len__(self) -> int:
        """Get number of steps.

        Returns:
            Total number of steps to iterate.
        """
        return self._n

    def __iter__(self):
        """Iterate through dataloader for specified number of steps.

        Yields:
            Batches from the dataloader, looping if necessary.
        """
        i = 0
        while i < len(self):
            for x in self.dataloader:
                if i == len(self):
                    break
                yield x
                i += 1


def nested_to_list(*args: Any) -> list[str]:
    """Flatten nested structures into list of strings.

    Recursively extracts strings from nested lists, tuples, and sets.

    Args:
        *args: Variable number of nested structures containing strings.

    Returns:
        Flattened list of strings.

    Raises:
        ValueError: If structure contains non-string, non-iterable values
            (except None, which returns empty list).
    """
    result = []

    for structure in args:
        if isinstance(structure, (list, tuple, set)):
            result.extend(nested_to_list(*structure))
        elif isinstance(structure, str):
            result.append(structure)
        elif structure is None:
            return []
        else:
            raise ValueError(f"Unexpected structure {structure}")

    return result


def ndim_filter(log: dict[str, Any], max_dim: int = 1) -> dict[str, Any]:
    """Filter log dictionary to entries with tensor dimensions <= max_dim.

    Args:
        log: Dictionary with tensor values.
        max_dim: Maximum number of dimensions to keep.

    Returns:
        Filtered dictionary containing only entries with <= max_dim dimensions.
    """
    return {
        k: v
        for k, v in log.items()
        if isinstance(v, torch.Tensor) and torch.as_tensor(v).ndim <= max_dim
    }


def get_gpu_tensors() -> list[torch.Tensor]:
    """Get all GPU tensors currently in memory.

    Scans garbage collector for all CUDA tensors and returns them sorted
    by size (largest first).

    Returns:
        List of CUDA tensors sorted by number of elements (descending).
    """
    import gc

    # Get all tensors currently on the GPU
    gpu_tensors = []
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) or (
                hasattr(obj, "data") and torch.is_tensor(obj.data)
            ):
                if obj.is_cuda:
                    gpu_tensors.append(obj)
        except Exception:
            pass  # Skip any object that throws an error

    gpu_tensors.sort(key=lambda x: x.numel(), reverse=True)

    return gpu_tensors


# from official FF repository
class InputMapping(nn.Module):
    """Fourier feature mapping for positional encoding.

    Maps input coordinates to higher-dimensional space using random Fourier
    features: [sin(2πxB^T), cos(2πxB^T)].
    """

    def __init__(self, B: torch.Tensor | None = None, factor: float = 1.0):
        """Initialize input mapping.

        Args:
            B: Random matrix for Fourier features. If None, must be set later.
            factor: Scaling factor for the random matrix.
        """
        super(InputMapping, self).__init__()
        self.B = factor * B

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Fourier feature mapping to input.

        Args:
            x: Input coordinates tensor.

        Returns:
            Mapped features tensor with shape (..., 2 * B.shape[0]).
        """

        x_proj = (2.0 * np.pi * x) @ self.B.T
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
