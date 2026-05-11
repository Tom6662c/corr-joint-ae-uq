from __future__ import annotations

from typing import Any
import datetime

import torch
import torch.distributed as distrib
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class DDPManager:
    """Manager for distributed data parallel (DDP) operations.

    Handles broadcasting, gathering, and model conversion for distributed
    training scenarios.
    """

    def __init__(self, store_port: int = 56895):
        """Initialize DDP manager.

        Args:
            store_port: Port number for TCPStore used in broadcasting.
        """
        self._store_port = store_port

        self.is_active = distrib.is_available() and distrib.is_initialized()
        if self.is_active:
            self.rank = distrib.get_rank()
            self.is_main = self.rank == 0
            self.size = distrib.get_world_size()
        else:
            self.rank = 0
            self.is_main = True
            self.size = 1
        self.store = None

    def broadcast(self, x: Any) -> Any:
        """Broadcast value from main process to all processes.

        Args:
            x: Value to broadcast (from main process) or receive (from others).

        Returns:
            Broadcasted value (same as input on main process).
        """
        if self.is_active:
            if self.store is None:
                self.store = distrib.TCPStore(
                    "127.0.0.1", self._store_port, self.size, self.is_main
                )

            if self.is_main:
                self.store.set("broadcasted_var", x)
                distrib.barrier()
            else:
                self.store.wait(["broadcasted_var"], datetime.timedelta(minutes=5))
                x = self.store.get("broadcasted_var")
                distrib.barrier()
        return x

    def gather(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Gather tensors from all processes.

        Args:
            x: Tensor to gather from current process.

        Returns:
            List of tensors from all processes (only valid on main process).
        """
        if self.is_active:
            res = [x.clone() for _ in range(self.size)]
            distrib.gather(x, res if self.is_main else None)
        else:
            res = [x]
        return res

    def convert_model(self, model: nn.Module, device_ids: list[int]) -> nn.Module:
        """Convert model to DDP if distributed training is active.

        Args:
            model: PyTorch model to convert.
            device_ids: List of device IDs for DDP.

        Returns:
            DDP-wrapped model if active, otherwise original model.
        """
        if self.is_active:
            model = DDP(model, device_ids=device_ids)
        return model
