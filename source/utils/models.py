from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Callable, Iterator
from typing import Any

import copy
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def get_last_layer(model: nn.Module, nested_sequential: bool = False) -> nn.Module:
    """Get last layer of neural network.

    Args:
        model: PyTorch model.
        nested_sequential: If True, only unwraps Sequential modules.
            If False, gets last module from all modules.

    Returns:
        Last layer module.
    """
    if nested_sequential:
        while isinstance(model, torch.nn.Sequential):
            model = model[-1]
    else:
        model = list(model.modules())[-1]
    return model


def replace_last_layer(model: nn.Module, resulting_channels: int) -> nn.Module:
    """Replace last layer of model with new layer having different output channels.

    Handles nested Sequential modules and preserves weights when possible.

    Args:
        model: PyTorch model to modify.
        resulting_channels: Desired number of output channels for new layer.

    Returns:
        New model with replaced last layer.
    """
    nested_sequentials = [model]

    while isinstance(nested_sequentials[-1][-1], torch.nn.Sequential):
        nested_sequentials.append(nested_sequentials[-1][-1])

    last_layer = nested_sequentials[-1][-1]

    last_layer_weight = last_layer.weight.clone()
    last_layer_bias = last_layer.bias.clone()

    increase = resulting_channels - last_layer.out_channels
    if increase > 0:
        print("increase", increase)
        last_layer_weight = torch.cat(
            [last_layer_weight] + [torch.zeros_like(last_layer_weight[:1])] * increase,
            dim=0,
        )
        last_layer_bias = torch.cat(
            [last_layer_bias] + [torch.zeros_like(last_layer_bias[:1])] * increase,
            dim=0,
        )
    elif increase < 0:
        print("decrease", -increase)
        last_layer_weight = last_layer_weight[:resulting_channels]
        last_layer_bias = last_layer_bias[:resulting_channels]

    last_layer_replacement = last_layer.__class__(
        last_layer.in_channels,
        resulting_channels,
        kernel_size=last_layer.kernel_size,
        bias=True,
    )
    last_layer_replacement.weight.data = last_layer_weight
    last_layer_replacement.bias.data = last_layer_bias

    for sequential in nested_sequentials[::-1]:
        last_layer_replacement = sequential.__class__(
            *sequential[:-1], last_layer_replacement
        )

    return last_layer_replacement


class NetWrapper:  # pylint: disable=too-many-instance-attributes,too-many-public-methods
    """Wrapper for neural network with optimizer, scheduler, and EMA support.

    Manages training state including optimizer, learning rate scheduler,
    exponential moving average (EMA), and best model tracking.
    """

    def __init__(
        self,
        net: nn.Module,
        optimizer_type: str = "adam",
        optimizer_params: dict[str, Any] | None = None,
        lr_step: float | None = None,
        scheduler_type: str = "lambda",
        steps: int | None = None,
        ema_alpha: float | None = None,
        ema_update_every: int = 1,
        use_ema_for_best: bool | None = None,
        device: str | torch.device = "cpu",
        ddp_active: bool = False,
    ):
        """Initialize network wrapper.

        Args:
            net: PyTorch neural network module.
            optimizer_type: Type of optimizer ("adam" supported).
            optimizer_params: Parameters for optimizer initialization.
            ema_alpha: EMA decay factor. If None, EMA is disabled.
            ema_update_every: Update EMA every N steps.
            use_ema_for_best: Whether to use EMA model for best model tracking.
                If None, uses ema_alpha is not None.
            device: Device to place network on.
            ddp_active: Whether to wrap network in DDP.

        Raises:
            Exception: If optimizer_type is not supported.
        """

        self._device = device
        self._step = 0

        self._requires_grad = True
        self.net = net
        self.net.to(self.device)
        self.net.eval()

        ## Set field to store best network
        ## -------------------------------
        if use_ema_for_best is None:
            use_ema_for_best = ema_alpha is not None
        self._use_ema_for_best = use_ema_for_best
        self._net_best = None
        self._score_best = None
        self._step_best = None

        ## Setup Exponential moving average (EMA)
        ## --------------------------------------
        self._ema_alpha = ema_alpha
        self._ema_update_every = ema_update_every
        if self._ema_alpha is not None:
            self._net_ema = self._make_copy(self.net)
        else:
            self._net_ema = None

        ## Initialize DDP
        ## --------------
        if ddp_active:
            self._net_ddp = DDP(self.net, device_ids=[self.device])
        else:
            self._net_ddp = self.net

        ## Set optimizer
        ## -------------

        params = list(self._net_ddp.parameters())
        param_groups = [{"params": params, **optimizer_params}]

        if optimizer_params["lr"] == 0:
            for param in params:
                param.requires_grad = False

        if optimizer_type.lower() == "adam":
            if ("weight_decay" in optimizer_params) and (
                optimizer_params["weight_decay"] > 0.0
            ):
                self.optimizer = torch.optim.AdamW(param_groups)
            else:
                self.optimizer = torch.optim.Adam(param_groups)
        else:
            raise Exception(f'Unsupported optimizer type: "{optimizer_type}"')

        ## Set scheduler
        ## --------------
        if scheduler_type is None:
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lambda _: 1
            )
        elif scheduler_type == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=steps, gamma=lr_step
            )
        elif scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=steps, eta_min=0.0
            )
        else:
            raise Exception(f'Unsupported scheduler type: "{scheduler_type}"')

    @property
    def device(self) -> str | torch.device:
        """Get device where network is located.

        Returns:
            Device string or torch.device object.
        """
        return self._device

    @property
    def step(self) -> int:
        """Get current training step.

        Returns:
            Current step number.
        """
        return self._step

    def get_net(
        self, use_ddp: bool = False, use_ema: bool = False, use_best: bool = False
    ) -> nn.Module:
        """Get network instance based on flags.

        Args:
            use_ddp: Return DDP-wrapped network.
            use_ema: Return EMA network if available.
            use_best: Return best network if available.

        Returns:
            Requested network instance.
        """
        if use_ddp:
            net = self._net_ddp
        elif use_ema:
            if self._net_ema is not None:
                net = self._net_ema
            else:
                net = self.net
        elif use_best:
            if self._net_best is not None:
                net = self._net_best
            else:
                if self._use_ema_for_best:
                    net = self._net_ema
                else:
                    net = self.net
        else:
            net = self.net
        return net

    def __call__(
        self,
        *args: Any,
        use_ddp: bool = False,
        use_ema: bool = False,
        use_best: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Forward pass through network.

        Args:
            *args: Positional arguments passed to network.
            use_ddp: Use DDP-wrapped network.
            use_ema: Use EMA network.
            use_best: Use best network.
            **kwargs: Keyword arguments passed to network.

        Returns:
            Network output.
        """
        return self.get_net(use_ddp=use_ddp, use_ema=use_ema, use_best=use_best)(
            *args, **kwargs
        )

    @property
    def lr(self) -> float:
        """Get current learning rate.

        Returns:
            Current learning rate from optimizer.
        """
        return self.optimizer.param_groups[0]["lr"]

    def train(self) -> None:
        """Set network to training mode."""
        self._net_ddp.train()

    def eval(self) -> None:
        """Set network to evaluation mode."""
        self._net_ddp.eval()

    @property
    def requires_grad_(self) -> bool:
        """Check if network requires gradients.

        Returns:
            True if gradients are required, False otherwise.
        """
        return self._requires_grad

    @requires_grad_.setter
    def requires_grad_(self, requires_grad: bool) -> None:
        """Set whether network requires gradients.

        Args:
            requires_grad: Whether gradients should be computed.
        """
        self.net.requires_grad_(requires_grad)
        self._requires_grad = requires_grad

    def increment(self) -> None:
        """Increment training step and update EMA if needed.

        Advances step counter, updates learning rate scheduler, and
        updates EMA network if configured.
        """
        self._step += 1
        self.scheduler.step()

        ## EMA step
        if (self._net_ema is not None) and (self.step % self._ema_update_every == 0):
            alpha = max(self._ema_alpha, 1 / (self.step // self._ema_update_every))
            for p, p_ema in zip(
                self.net.parameters(), self._net_ema.parameters(), strict=True
            ):
                p_ema.data.mul_(1 - alpha).add_(p.data, alpha=alpha)

    def clip_grad_norm(self, max_norm: float | None) -> None:
        """Clip gradient norms.

        Args:
            max_norm: Maximum norm value. If None, no clipping is performed.
        """
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self._net_ddp.parameters(), max_norm=max_norm
            )

    @contextmanager
    def set_ddp_sync(self, active: bool = True) -> Iterator[None]:
        """Context manager to temporarily enable/disable DDP gradient sync.

        Args:
            active: Whether to enable gradient synchronization.

        Yields:
            None (context manager).
        """
        if isinstance(
            self._net_ddp, torch.nn.parallel.distributed.DistributedDataParallel
        ):
            old_val = self._net_ddp.require_backward_grad_sync
            self.net.require_backward_grad_sync = (
                active  # pylint: disable=attribute-defined-outside-init
            )
            try:
                yield
            finally:
                self.net.require_backward_grad_sync = (
                    old_val  # pylint: disable=attribute-defined-outside-init
                )
        else:
            try:
                yield
            finally:
                pass

    def update_best(self, score: float | None) -> None:
        """Update best model if score improves.

        Args:
            score: Score to compare. Lower is better. If None, no update.
        """
        if score is not None:
            if (self._score_best is None) or (score <= self._score_best):
                if self._use_ema_for_best and (self._net_ema is not None):
                    self._net_best = self._make_copy(self._net_ema)
                else:
                    self._net_best = self._make_copy(self.net)
                self._score_best = score
                self._step_best = self._step

    @staticmethod
    def _make_copy(network: nn.Module) -> nn.Module:
        """Create a deep copy of network in eval mode without gradients.

        Args:
            network: Network to copy.

        Returns:
            Deep copy of network with requires_grad=False and in eval mode.
        """
        network = copy.deepcopy(network)
        network.requires_grad_(False)
        network.eval()
        return network

    ## Save and load
    ## -------------
    def state_dict(self) -> dict[str, Any]:
        """Get state dictionary for saving.

        Returns:
            Dictionary containing all state (network, optimizer, scheduler,
            EMA, best model, scores, steps).
        """
        state_dict = dict(
            step=self._step,
            net=self.net.state_dict(),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            net_ema=self._net_ema.state_dict() if (self._net_ema is not None) else None,
            net_best=(
                self._net_best.state_dict() if (self._net_best is not None) else None
            ),
            score_best=self._score_best,
            step_best=self._step_best,
        )
        return state_dict

    @staticmethod
    def remove_compiler_info(state_dict: dict[str, Any]) -> dict[str, Any]:
        """Remove compiler-specific prefixes from state dict keys.

        Removes "_orig_mod." prefixes added by torch.compile.

        Args:
            state_dict: State dictionary with compiler prefixes.

        Returns:
            State dictionary with prefixes removed.
        """
        return {key.replace("_orig_mod.", ""): val for key, val in state_dict.items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load state dictionary.

        Args:
            state_dict: State dictionary to load.
        """

        self._step = state_dict["step"]
        self.net.load_state_dict(self.remove_compiler_info(state_dict["net"]))
        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.scheduler.load_state_dict(state_dict["scheduler"])
        if (self._net_ema is not None) and (state_dict["net_ema"] is not None):
            self._net_ema.load_state_dict(
                self.remove_compiler_info(state_dict["net_ema"])
            )
        if state_dict["net_best"] is None:
            self._net_best = None
        else:
            self._net_best = self._make_copy(self.net)
            self._net_best.load_state_dict(
                self.remove_compiler_info(state_dict["net_best"])
            )
        self._score_best = state_dict["score_best"]
        self._step_best = state_dict["step_best"]
