from __future__ import annotations

from typing import Any

import numpy as np
import random
import torch


def set_random_seed(random_seed: int = 0) -> None:
    """Set random seed for all random number generators.

    Sets seeds for Python's random, NumPy, PyTorch CPU, and PyTorch CUDA
    random number generators.

    Args:
        random_seed: Seed value to use for all generators.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.random.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)


class EncapsulatedRandomState:
    """Context manager that temporarily sets random seed and restores state.

    Saves the current state of all random number generators, sets them to
    a specified seed, and restores the original state on exit.
    """

    def __init__(self, random_seed: int | None = 0):
        """Initialize encapsulated random state context manager.

        Args:
            random_seed: Seed to use when entering context. If None, no
                seed is set (acts as no-op).
        """
        self._random_seed = random_seed
        self._random_state = None
        self._np_random_state = None
        self._torch_random_state = None
        self._torch_cuda_random_state = None

    def __enter__(self) -> "EncapsulatedRandomState":
        """Enter context and set random seed.

        Returns:
            Self for use as context manager.
        """
        if self._random_seed is not None:
            self._random_state = random.getstate()
            self._np_random_state = np.random.get_state()
            self._torch_random_state = torch.random.get_rng_state()
            self._torch_cuda_random_state = {
                i: torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())
            }

            random.seed(self._random_seed)
            np.random.seed(self._random_seed)
            torch.random.manual_seed(self._random_seed)
            torch.cuda.manual_seed_all(self._random_seed)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any | None,
    ) -> None:
        """Exit context and restore random state.

        Args:
            exc_type: Exception type if exception occurred.
            exc_val: Exception value if exception occurred.
            exc_tb: Exception traceback if exception occurred.
        """
        if self._random_seed is not None:
            random.setstate(self._random_state)
            np.random.set_state(self._np_random_state)
            torch.random.set_rng_state(self._torch_random_state)
            for i, random_state in self._torch_cuda_random_state.items():
                torch.cuda.set_rng_state(random_state, i)
