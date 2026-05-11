#!python
# pylint: disable=too-many-lines,unused-argument,unnecessary-lambda,unnecessary-lambda-assignment
from __future__ import annotations

from pathlib import Path
import inspect
import datetime
from collections import defaultdict, ChainMap
from collections.abc import Callable
from datetime import timedelta
from typing import Any
import numpy as np
import json
import tqdm.auto as tqdm
import plotly
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchinfo
from einops import rearrange, parse_shape, repeat
from . import utils
from .distribution_training import (
    ParametersetDescription,
    DistributionParameter,
    DistributionDescription,
    get_nll_and_entropy,
)
from .distribution_training.distribution_factory import get_available_distributions
from .distribution_evaluation import base_metrics
from .utils.tensors import (
    tree_cat,
    tree_first_level,
    tree_map,
    tree_map_all,
    move_to_device,
)


## Trainer
## =======
class JointTrainer:
    """Trainer for joint probabilistic models with uncertainty quantification.

    Handles training, evaluation, benchmarking, and logging for models that predict
    both mean and covariance parameters of distributions.
    """

    def __init__(
        self,
        model: Any,
        batch_size: int,
        max_chunk_size: int | None = None,
        output_folder: str | Path | None = None,
        gradient_clip_val: float | None = None,
        overfit: bool = False,
        num_workers: int = 0,
        max_benchmark_samples: int = 256,
        eval_samples: int | None = None,
        max_eval_samples: int | None = None,
        uncertainty_scale: float = 1 / 4,
        kl_factor: float = 1,
        nppc_loss: bool = False,
        deterministic: bool = False,
        slurm_job_id: str | None = None,
        dist_sample_sigmas: np.ndarray = np.linspace(-2, 2, 9, True),
        dist_sample_direction_max: int = 8,
        random_dist_samples: int = 8,
        fallback_log_prob_value: float | torch.Tensor | None = None,
        fallback_svd_rotation: bool = False,
        eval_subset_seed: int = 0,
    ) -> None:
        """Initialize the joint trainer.

        Args:
            model: The model to train (must have data_module, ddp, net attributes).
            batch_size: Batch size for training.
            max_chunk_size: Maximum chunk size for gradient accumulation.
            output_folder: Folder to save checkpoints and logs.
            gradient_clip_val: Maximum gradient norm for clipping.
            overfit: Whether to overfit on a fixed batch.
            num_workers: Number of data loader workers.
            max_benchmark_samples: Maximum samples for benchmarking.
            eval_samples: Number of samples for evaluation.
            max_eval_samples: Maximum samples for evaluation.
            uncertainty_scale: Scaling factor for uncertainty losses.
            kl_factor: Scaling factor for KL divergence loss.
            nppc_loss: Whether to use NPPC loss.
            deterministic: Whether to use deterministic algorithms.
            slurm_job_id: SLURM job ID for logging.
            dist_sample_sigmas: Sigma values for distribution sampling.
            dist_sample_direction_max: Maximum direction samples.
            random_dist_samples: Number of random distribution samples.
        """

        self.model = model
        self.status_msgs = None
        self.deterministic = deterministic
        self.slurm_job_id = slurm_job_id

        output_folder = Path(output_folder)
        self.output_folder = output_folder
        self.gradient_clip_val = gradient_clip_val
        self.overfit = overfit
        self.num_workers = num_workers
        self.max_benchmark_samples = max_benchmark_samples
        self.eval_samples = eval_samples
        self.max_eval_samples = (
            eval_samples if max_eval_samples is None else max_eval_samples
        )
        self.svd_keep_top = self.model.n_dirs
        ## Set batch size
        ## --------------

        self.eval_subset_seed = eval_subset_seed
        self.uncertainty_scale = uncertainty_scale
        self.kl_factor = kl_factor
        self.nppc_loss = nppc_loss
        ## Use batches accumulation if necessary
        self.dist_sample_sigmas = dist_sample_sigmas
        self.dist_sample_direction_max = dist_sample_direction_max
        self.random_dist_samples = random_dist_samples

        self.fallback_log_prob_value = fallback_log_prob_value
        self.fallback_svd_rotation = fallback_svd_rotation
        self.batch_size = getattr(
            self.model.data_module, "batch_size", batch_size // model.ddp.size
        )
        self.max_chunk_size = (
            None if max_chunk_size is None else min(max_chunk_size, self.batch_size)
        )

        self.train_set = self.model.data_module.get_subset(self.model.trainset_name)

        ## Store a fixed batch from the validation set (for visualizations and benchmarking)
        ## ---------------------------------------------------------------------------------
        self.fixed_batch, self.eval_batches = model.data_module.get_eval_batches(
            batch_size=self.batch_size,
            eval_batch_size=self.batch_size,
        )

        self.benchmark_batch_size = (
            getattr(
                self.model.data_module,
                "benchmark_batch_size",
                len(tree_first_level(next(iter(self.eval_batches.values()))))
                // model.ddp.size,
            )
            if False
            else 1
        )

    @property
    def distortion(self) -> Any:
        """The distortion model for data augmentation."""
        return self.model.distortion_model

    def train(
        self,
        n_steps: int | None = None,
        n_epochs: int | None = None,
        log_every: int | None = None,
        benchmark_every: int | None = None,
        html_min_interval: int = 60,
        save_min_interval: int | None = None,
        random_seed: int = 43,
        keep_log_history: bool = False,
        disable_tqdm: bool = False,
    ) -> None:
        """Train the model for specified steps or epochs.

        Args:
            n_steps: Number of training steps (None to use epochs).
            n_epochs: Number of training epochs (None to use steps).
            log_every: Log every N steps.
            benchmark_every: Benchmark every N steps.
            html_min_interval: Minimum seconds between HTML updates.
            save_min_interval: Minimum seconds between checkpoints.
            random_seed: Random seed for reproducibility.
            keep_log_history: Whether to keep full log history.
            disable_tqdm: Whether to disable progress bars.
        """

        model = self.model

        ## Initializing random state
        ## -------------------------
        utils.set_random_seed(random_seed)

        ## PyTorch settings
        ## ---------------
        torch.backends.cudnn.benchmark = not self.deterministic
        torch.use_deterministic_algorithms(self.deterministic)
        # torch.backends.cudnn.deterministic = True  # !!Warning!!: This makes things run A LOT slower
        # torch.autograd.set_detect_anomaly(True)  # !!Warning!!: This also makes things run slower

        ## Test step
        ## ---------
        batch = self.split_batch(self.fixed_batch, self.max_chunk_size)[0]
        self.chunked_step(batch, subset="fixed", inner_chunks=True)

        ## Initializing data loaders
        ## -------------------------

        dataloader = self.model.data_module.get_dataloader(
            dataset=self.train_set,
            batch_size=self.batch_size,
            drop_last=True,
            num_workers=self.num_workers,
            shuffle=True,
            persistent_workers=self.num_workers > 0,
            # pin_memory=True,
            num_replicas=model.ddp.size,
            rank=model.ddp.rank,
            seed=random_seed,
        )

        ## Set logging periods
        ## -------------------
        if model.ddp.is_main:
            ## Initialize train logging
            ## ------------------------
            model.eval()
            model.training_data = self.init_training_data()

            ## Set up output folder
            ## --------------------
            if self.output_folder is not None:
                self.output_folder.mkdir(parents=True, exist_ok=True)

            ## Set up console logging
            ## ----------------------
            header = []
            header.append(f"Output folder: {self.output_folder}")
            # header.append(
            #     f"Batch size: {self.batch_size * model.ddp.size} = {self.batch_size // self.n_chunks} x {self.n_chunks} x {model.ddp.size} (chunk size x accumulation x GPUs)"
            # )
            header.append(
                f"Number of steps in epoch: {len(dataloader)}; Logging every {log_every}. Benchmarking every {benchmark_every}"
            )
            header.append(f"Start time: {datetime.datetime.now()}")
            header.append(f"Device: {model.device}")
            header.append(f"Number of GPUs: {model.ddp.size}")
            header.append(f"Number of workers: {self.num_workers}")
            header.append(f"Batch size: {self.batch_size}")
            header.append(f"Max chunk size: {self.max_chunk_size}")
            header.append(f"Log every: {log_every}")
            header.append(f"Benchmark every: {benchmark_every}")
            header.append(f"Save min interval: {save_min_interval}")
            model.training_data["header"] = header
            print("\n".join(header))
            self.status_msgs = utils.StatusMessages(
                [
                    "train_subset",
                    "valid_subset",
                    "valid_set",
                    "state",
                    "step",
                    "next",
                    "lr",
                ]
            )

        ## Initialize timers
        ## -----------------
        timers = dict(
            html=utils.Timer(html_min_interval, reset=False),
            save=utils.Timer(save_min_interval, reset=True),
        )

        full_train_log_history = []
        log_history = defaultdict(list)
        nan_counter = 0
        model.train()

        ## Training loop
        ## -------------
        loop_loader = utils.LoopLoader(dataloader, n_steps=n_steps, n_epochs=n_epochs)
        tbar = tqdm.tqdm(
            loop_loader, ncols=0, disable=not model.ddp.is_main or disable_tqdm
        )
        for i_step, batch in enumerate(tbar):
            elapsed = tbar.format_dict["elapsed"]
            rate = tbar.format_dict["rate"]

            if model.ddp.is_main:
                self.status_msgs.set("state", "Training...")
                self.status_msgs.set("step", f"Step: {self.model.net.step}")
                self.status_msgs.set(
                    "next",
                    "Next: "
                    + ", ".join([f"{key}: {val}" for key, val in timers.items()]),
                )
                self.status_msgs.set("lr", f"Learning rate: {self.model.net.lr}")

            ## Train step
            ## ----------
            if self.overfit:
                batch = self.fixed_batch

            if model.ddp.is_main:
                if i_step == len(loop_loader) - 1:
                    benchmark_flag = True
                elif benchmark_every is not None:
                    benchmark_flag = (i_step + 1) % benchmark_every == 0
                else:
                    benchmark_flag = (i_step + 1) % len(dataloader) == 0

                if benchmark_flag or (model.net.step == 1):
                    log_flag = True
                elif log_every is not None:
                    log_flag = model.net.step % log_every == 0
                else:
                    log_flag = False
            else:
                log_flag = False
                benchmark_flag = False

            logs = []
            model.net.optimizer.zero_grad()

            (
                objective,
                nan_counter,
                log,
                large_infos,
                efficient_association_dict,
                parameter_names,
            ) = self.chunked_step(
                batch,
                eval=log_flag or keep_log_history,
                subset="train",
                inner_chunks=False,
                disable_tqdm=disable_tqdm,
                do_backward=True,
                return_logs=log_flag or keep_log_history,
                max_chunk_size=self.max_chunk_size,
                # remove_large_keys: bool = True,
                # num_chunks_to_move: int = 32,
            )

            if keep_log_history:
                full_train_log_history.append(utils.ndim_filter(log))

            model.net.clip_grad_norm(self.gradient_clip_val)

            if nan_counter > 0:
                bias_gradients = {
                    key: value.sum().item()
                    for key, value in log.items()
                    if key.endswith("_grad")
                }
                print(
                    f" NaN in gradients in step:{i_step}, nan_counter: {nan_counter}, objective: {objective}"
                )
                print(f" bias_gradients: {bias_gradients}")

            else:
                model.net.optimizer.step()
            model.net.increment()
            logs_dict = {}

            ## Logging, benchmarking & save
            ## ----------------------------
            if model.ddp.is_main and log_flag:
                slurm_remaining = utils.get_slurm_remaining_time()
                tqdm_remaining = timedelta(
                    seconds=(elapsed / tbar.n * tbar.total) if tbar.n else 0
                )
                tbar.set_postfix(
                    slurm=str(slurm_remaining),
                    tqdm=str(tqdm_remaining),
                    fast_enough=(
                        None
                        if slurm_remaining is None
                        else (tqdm_remaining < slurm_remaining)
                    ),
                )

                logs_dict["train"] = log

                model.eval()

                self.status_msgs.set("state", "Running subset batches...")
                for name, batch_list in self.eval_batches.items():
                    logs = []
                    for batch in batch_list:

                        (
                            objective,
                            nan_counter,
                            log,
                            large_infos,
                            efficient_association_dict,
                            parameter_names,
                        ) = self.chunked_step(
                            batch,
                            do_backward=False,
                            eval=True,
                            eval_sampling=False,
                            subset=name,
                            disable_tqdm=disable_tqdm,
                            max_chunk_size=self.max_chunk_size,
                            inner_chunks=False,
                            remove_large_keys=False,
                            return_logs=True,
                            reused_seed=self.eval_subset_seed,
                        )
                        logs.append(log)
                    logs_dict[name] = tree_cat(
                        move_to_device(logs, "cpu"), ignore_shape=True
                    )

                for field, log in logs_dict.items():
                    if field == "train":
                        continue
                    self.log_batch(log, field)
                    log_history[field].append(utils.ndim_filter(log))

                large_logs = {
                    key: tree_cat(value, ignore_short=True, ignore_shape=True)
                    for key, value in log_history.items()
                }

                if keep_log_history:
                    large_logs["full_train"] = tree_cat(
                        full_train_log_history, ignore_short=True, ignore_shape=True
                    )

                if benchmark_flag:
                    self.status_msgs.set("state", "Running benchmark...")
                    with utils.EncapsulatedRandomState(random_seed + 2):
                        # pylint: disable=assignment-from-none
                        score, _, _, _ = self.benchmark(
                            shuffle=True,
                            reused_seed=None,
                        )
                    model.net.update_best(score)
                    if timers["save"]:
                        self.save(
                            model,
                            logs=logs_dict,
                            large_logs=large_logs,
                        )
                        timers["save"].reset()

                if timers["html"]:
                    self.status_msgs.set("state", "Writing HTML ...")
                    self.log_html()
                    timers["html"].reset()

                model.train()

        self.save(
            model,
            logs=logs_dict,
            large_logs=large_logs,
        )

    def eval(
        self,
        eval_samples: bool | int | None = None,
        subset: str = "valid_set",
        info: bool = False,
        random_seed: int = 43,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        """Evaluate the model on a dataset subset.

        Args:
            eval_samples: Whether/how many samples to use for evaluation.
            subset: Name of dataset subset to evaluate.
            info: Whether to include additional info.
            random_seed: Random seed for evaluation.
            **kwargs: Additional arguments passed to benchmark.

        Returns:
            Tuple of (logs, large_infos, parameter_names).
        """

        try:
            self.model.training_data
        except AttributeError:
            self.model.training_data = self.init_training_data()
        if self.status_msgs is None:
            self.status_msgs = utils.StatusMessages((subset, "state"))
        self.model.eval()
        if eval_samples is None:
            eval_samples = self.model.bayesian_net.is_bayesian
        self.status_msgs.set("state", f"Running {subset} set...")

        with utils.EncapsulatedRandomState(random_seed):
            score, logs, large_infos, parameter_names = self.benchmark(
                eval_samples=bool(eval_samples),
                dataset_name=subset,
                info=info,
                log_results=False,
                shuffle=True,
                reused_seed=None,
                **kwargs,
            )

        return logs, large_infos, parameter_names

    def save(
        self,
        model: Any,
        logs: dict[str, Any],
        large_logs: dict[str, Any] | None = None,
    ) -> None:
        """Save model checkpoint and logs.

        Args:
            model: The model to save.
            logs: Dictionary of logs to save.
            large_logs: Optional large logs dictionary.
        """
        if self.output_folder is not None:
            self.status_msgs.set("state", "Saving...")
            torch.save(model.state_dict(), self.output_folder / "checkpoint.pt")

            with open(self.output_folder / "checkpoint.txt", "w") as f:
                f.write(f"Step: {model.net.step}\n")
                f.write(f"Time: {datetime.datetime.now()}\n")
                f.write("\n".join(model.training_data["header"]))
                f.write(" ".join(f"{k}={v}" for k, v in self.model.input_args.items()))
                f.write(f"Slurm job ID: {self.slurm_job_id}")

            if large_logs is not None:
                torch.save(large_logs, self.output_folder / "large_logs.pt")

            for log_name, log in logs.items():
                list_log = tree_map(
                    lambda x: x.tolist(),
                    {
                        key: val
                        for key, val in log.items()
                        if tree_map_all(lambda x: x.ndim <= 2, val)
                        and not self.is_large_key(key)
                    },
                )
                with open(self.output_folder / f"{log_name}.json", "w") as f:
                    json.dump(list_log, f)

    def split_batch(
        self, batch: tuple[Any, ...], max_chunk_size: int | None
    ) -> list[tuple[Any, ...]]:
        """Split a batch into smaller chunks for gradient accumulation.

        Args:
            batch: Input batch tuple.
            max_chunk_size: Maximum size of each chunk.

        Returns:
            List of batch chunks.
        """

        return self.model.split_batch(batch, max_chunk_size)

    def nppc_extended_loss(
        self,
        parameters: tuple[torch.Tensor, ...],
        x_org: torch.Tensor | None,
        mask: torch.Tensor | None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Compute extended NPPC loss with direction and length components.

        Args:
            parameters: Distribution parameters tuple.
            x_org: Original/ground truth data.
            mask: Optional mask for valid data points.

        Returns:
            Tuple of (loss_dict, analysis_dict).
        """
        x_restored = self.model.parameterset_description.get_parameter_of_name(
            parameters, "loc", "mean"
        )
        cov_factor = self.model.parameterset_description.get_parameter_of_name(
            parameters, "cov_factor"
        )

        cov_diag_var = self.model.parameterset_description.get_parameter_of_name(
            parameters, "cov_diag"
        )
        if cov_diag_var is None:
            cov_diag_std = self.model.parameterset_description.get_parameter_of_name(
                parameters, "scale", "std"
            )
            if cov_diag_std is None:
                cov_diag_std = torch.ones_like(x_restored)
                d_return = None
            else:
                d_return = cov_diag_std
            cov_diag_var = torch.square(cov_diag_std)
        else:
            cov_diag_std = torch.sqrt(cov_diag_var)
            d_return = cov_diag_std

        if cov_factor is None:
            cov_factor = x_restored.new_zeros(
                x_restored.shape[0], 0, *x_restored.shape[1:]
            )
            w_mat_return = None
        else:
            w_mat_return = cov_factor
            diag_w_mat_squared = w_mat_return.detach().square().sum(dim=1)
            diag_w_mat = torch.sqrt(diag_w_mat_squared)
            if d_return is not None:
                diag_joint = torch.sqrt(diag_w_mat_squared + cov_diag_var)

        logs = {}
        if x_restored is not None:
            logs["x_restored"] = x_restored.detach()
        if d_return is not None:
            logs["d"] = d_return.detach()
        if w_mat_return is not None:
            logs["w_mat"] = w_mat_return.detach()
            logs["diag_w_mat"] = diag_w_mat
            if d_return is not None:
                logs["diag_joint"] = diag_joint

        if mask is not None:
            x_restored = torch.where(
                mask, x_restored, x_restored.new_zeros(()) if x_org is None else x_org
            )

        if x_org is None:
            return {}, logs

        cov_factor_flat = cov_factor.flatten(2)
        cov_factor_norms = cov_factor_flat.norm(dim=2)
        cov_factor_normed = cov_factor_flat / cov_factor_norms.unsqueeze(2)
        cov_factor_detached = cov_factor_flat.detach()

        error_flat = (x_org - x_restored).flatten(1)
        err_mse = torch.square(error_flat).mean(dim=1)
        err_mae = torch.abs(error_flat).mean(dim=-1)
        error_detached = error_flat.detach()

        ## Normalizing by the error's norm
        ## -------------------------------
        err_norm = error_detached.norm(dim=1, keepdim=True)
        error_normed = error_detached / err_norm
        cov_factor_norms = cov_factor_norms / err_norm

        ## W hat loss
        ## ----------
        error_projected = torch.einsum("bki,bi->bk", cov_factor_normed, error_normed)
        reconst_err = 1 - torch.square(error_projected).sum(dim=1)
        error_projected_detached = error_projected.detach()
        cov_factor_normed = cov_factor_normed.detach()

        ## W norms loss
        ## ------------
        second_moment_mse = torch.square(
            torch.square(cov_factor_norms) - torch.square(error_projected_detached)
        )

        err_squared = torch.square(error_normed)
        sigma_squared = cov_diag_var.flatten(1)
        joint_sigma_squared = sigma_squared + torch.square(cov_factor_detached).sum(
            dim=1
        )

        # variant a

        diag_nll_naive = err_squared / (2 * sigma_squared) + 0.5 * torch.log(
            sigma_squared
        )
        diag_mse_naive = torch.square(joint_sigma_squared - err_squared)

        # variant b
        remaining_err_squared = torch.square(
            error_detached
            - torch.einsum(
                "bki,bk->bi", cov_factor_detached, error_projected_detached
            ).detach()
        )
        diag_nll_direction = remaining_err_squared / (
            2 * sigma_squared
        ) + 0.5 * torch.log(sigma_squared)
        diag_mse_direction = torch.square(sigma_squared - remaining_err_squared)

        # variant c
        full_diag_mse = torch.square(sigma_squared - err_squared)
        full_diag_nll = err_squared / (2 * sigma_squared) + 0.5 * torch.log(
            sigma_squared
        )

        return {
            "mse": err_mse.mean(),
            "mae": err_mae.mean(),
            "direction": reconst_err.mean(),
            "length": second_moment_mse.mean(),
            "diag_naive_mse": diag_mse_naive.mean(),
            "diag_naive_nll": diag_nll_naive.mean(),
            "diag_direction_mse": diag_mse_direction.mean(),
            "diag_direction_nll": diag_nll_direction.mean(),
            "diag_full_mse": full_diag_mse.mean(),
            "diag_full_nll": full_diag_nll.mean(),
        }, {
            "err_mse": err_mse.detach(),
            "err_mae": err_mae.detach(),
            **logs,
            "err_proj": error_projected_detached,
            "w_norms": cov_factor_norms.detach(),
            "reconst_err": reconst_err.detach(),
            "second_moment_mse": second_moment_mse.detach(),
        }

    @property
    def loss_portions(self) -> dict[str, float]:
        """Get loss portion weights based on training step.

        Returns:
            Dictionary mapping loss names to their weights.
        """
        step = self.model.net.step

        start_step2 = 0  # 20000
        start_step3 = start_step2 + 10000
        start_step4 = start_step3 + 10000
        steepness2 = 1  # 5000
        steepness3 = 5000
        steepness4 = 5000
        # start_step = 0

        # end_factor1 = np.clip((step - 30000) / 5000, 0, 1)
        end_factor2 = np.clip((step - start_step2) / steepness2, 0, 1)
        end_factor3 = np.clip((step - start_step3) / steepness3, 0, 1)
        end_factor4 = np.clip((step - start_step4) / steepness4, 0, 1)

        portion_dict = {
            "m": 1,
        }
        if len(self.model.parameterset_description.parameter_tuple) == 3:
            if self.nppc_loss:
                portion_dict.update(
                    {
                        "direction": self.uncertainty_scale * end_factor2,
                        "length": self.uncertainty_scale * end_factor3,
                        "LRd": self.uncertainty_scale * end_factor4,
                    }
                )
            else:
                portion_dict.update(
                    {
                        # "d": (end_factor2 - end_factor3) * self.uncertainty_scale,
                        # "lr": (end_factor2 - end_factor3) * self.uncertainty_scale,
                        # "lrd": end_factor3 * self.uncertainty_scale,
                        # "lrd": end_factor2
                        # * self.uncertainty_scale,
                        # "lrd": self.uncertainty_scale,
                        "mlrd": self.uncertainty_scale,
                    }
                )
        elif len(self.model.parameterset_description.parameter_tuple) == 2:
            portion_dict.update(
                {
                    # "d": (end_factor2) * self.uncertainty_scale
                    # "d": self.uncertainty_scale
                    "md": self.uncertainty_scale,
                }
            )

        if self.model.parameterset_description.meta_sampling:
            portion_dict = {f"mix{key}": value for key, value in portion_dict.items()}

        if self.model.bayesian_net.is_variational:
            portion_dict.update(kl_loss=self.kl_factor)

        {
            # "d": 1,
            # "m": 1 - end_factor3,
            # "d": end_factor2 / 4,
            # "d": (end_factor2 - end_factor3) / 4,
            # "lr": (end_factor2 - end_factor3) / 4,
            # "lrd": end_factor3 / 4,
            # # "mlrd": end_factor3,
            # "lr": (end_factor2) / 4,
            # "LRd": end_factor3 / 4,
            # "mse": 0,
            # "mae": 0,
            # "direction": end_factor1, # direction
            # "length": end_factor2, # length
            # "diag_naive_mse": 0,
            # "diag_naive_nll": 0,
            # "diag_direction_mse": 0,
            # "diag_direction_nll": 0,
            # "diag_full_mse": 0,
            # "diag_full_nll": 1,
        }

        return portion_dict

    @property
    def nppc_loss_gradients_active(self) -> dict[str, np.ndarray]:
        """Get gradient activation arrays for NPPC loss components.

        Returns:
            Dictionary mapping loss names to boolean arrays indicating active gradients.
        """
        mean_idx = self.model.parameterset_description.get_parameter_index(
            "loc", "mean"
        )
        cov_factor_idx = self.model.parameterset_description.get_parameter_index(
            "cov_factor"
        )
        diag_idx = self.model.parameterset_description.get_parameter_index(
            "cov_diag", "scale", "std"
        )

        empty_array = np.full(
            (len(self.model.parameterset_description.parameter_tuple),), False
        )

        mean_grad_array = empty_array.copy()
        mean_grad_array[mean_idx] = True
        cov_factor_grad_array = empty_array.copy()
        if cov_factor_idx is not None:
            cov_factor_grad_array[cov_factor_idx] = True
        diag_grad_array = empty_array.copy()
        if diag_idx is not None:
            diag_grad_array[diag_idx] = True

        mean_grads = "mse", "mae"
        cov_factor_grads = "direction", "length"
        diag_grads = (
            "diag_naive_mse",
            "diag_naive_nll",
            "diag_direction_mse",
            "diag_direction_nll",
            "diag_full_mse",
            "diag_full_nll",
        )

        return {
            **{key: mean_grad_array for key in mean_grads},
            **{key: cov_factor_grad_array for key in cov_factor_grads},
            **{key: diag_grad_array for key in diag_grads},
        }

    @property
    def parameter_gradients_active(self) -> np.ndarray:
        """Get boolean array indicating which parameters have active gradients.

        Returns:
            Boolean array of shape (n_parameters,).
        """
        used_losses = {key for key, value in self.loss_portions.items() if value > 0}

        nppc_gradients = self.nppc_loss_gradients_active

        nppc_grads = [
            value for key, value in nppc_gradients.items() if key in used_losses
        ]
        if nppc_grads:
            nppc_grads = np.stack(nppc_grads).any(axis=0)
        else:
            nppc_grads = np.full(
                (len(self.model.parameterset_description.parameter_tuple),), False
            )

        dist_grads = used_losses.difference(nppc_gradients.keys())

        distribution_description_dict = get_available_distributions(
            self.model.parameterset_description
        )

        dist_gradients = [
            distribution_description_dict[key].parameter_gradient_indicators
            for key in dist_grads
        ]

        if dist_gradients:
            dist_gradients = np.stack(dist_gradients).any(axis=0)
        else:
            dist_gradients = np.full(
                (len(self.model.parameterset_description.parameter_tuple),), False
            )

        return np.logical_or(nppc_grads, dist_gradients)

    def inner_step(
        self,
        batch: tuple[Any, ...],
        eval: bool = False,
        eval_sampling: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...] | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        int,
        tuple[int, ...],
    ]:
        """Perform a single forward step.

        Args:
            batch: Input batch.
            eval: Whether in evaluation mode.
            eval_sampling: Whether to sample for evaluation.

        Returns:
            Tuple of (x_distorted, x_org, parameters, sampled_parameters, mask,
                     masked_gt, foreground_count, total_count, event_shape).
        """
        x_distorted, x_org, mask = self.model.process_batch(batch)
        (
            parameters,
            masked_gt,
            mask,
            foreground_count,
            total_count,
            event_shape,
        ) = self.model.restore(
            x_distorted,
            gt=x_org,
            mask=mask,
            use_best=True,
            use_ddp=True,
            return_meta_info=True,
            eval=eval,
        )
        assert not any(torch.isnan(param).any() for param in parameters)

        if eval_sampling:
            with torch.no_grad():
                sampled_parameters = self.model.restore(
                    x_distorted,
                    use_best=False,
                    use_ddp=True,
                    return_meta_info=False,
                    eval=eval,
                    eval_samples=self.max_eval_samples,
                )
        else:
            sampled_parameters = None

        return (
            x_distorted,
            x_org,
            parameters,
            sampled_parameters,
            mask,
            masked_gt,
            foreground_count,
            total_count,
            event_shape,
        )

    def inner_multi_step(
        self,
        batch: tuple[Any, ...],
        eval: bool = False,
        eval_sampling: bool = False,
        inner_max_chunk_size: int | None = None,
        disable_tqdm: bool = False,
        reused_seed: int | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...] | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        int,
        tuple[int, ...],
    ]:
        """Perform forward step, optionally splitting into chunks.

        Args:
            batch: Input batch.
            eval: Whether in evaluation mode.
            eval_sampling: Whether to sample for evaluation.
            inner_max_chunk_size: Maximum chunk size for splitting.
            disable_tqdm: Whether to disable progress bars.
            reused_seed: If set, use this seed for EncapsulatedRandomState to ensure
                         all chunks use the same random state.

        Returns:
            Tuple of step results (same as inner_step).
        """
        if inner_max_chunk_size is None:
            with utils.EncapsulatedRandomState(reused_seed):
                return self.inner_step(batch, eval=eval, eval_sampling=eval_sampling)
        else:
            splitted_batch = self.split_batch(batch, inner_max_chunk_size)
            n_chunks = len(splitted_batch)

            if n_chunks > self.model.ddp.size:
                splitted_batch = tqdm.tqdm(
                    splitted_batch,
                    dynamic_ncols=True,
                    leave=False,
                    disable=disable_tqdm or n_chunks <= 1,
                )

            results = []
            for i_chunk, chunk in enumerate(splitted_batch):
                last_part = i_chunk == n_chunks - 1
                with (
                    self.model.net.set_ddp_sync(last_part),
                    utils.EncapsulatedRandomState(reused_seed),
                ):
                    results.append(
                        self.inner_step(chunk, eval=eval, eval_sampling=eval_sampling)
                    )

            (
                x_distorted_list,
                x_org_list,
                parameters_list,
                sampled_parameters_list,
                mask_list,
                masked_gt_list,
                foreground_count_list,
                total_count_list,
                event_shape_list,
            ) = zip(*results, strict=True)

            parameters_zipped = zip(*parameters_list, strict=True)
            parameters = tuple(torch.cat(param, dim=0) for param in parameters_zipped)

            if eval_sampling:
                sampled_parameters_zipped = zip(*sampled_parameters_list, strict=True)
                sampled_parameters = tuple(
                    torch.cat(param, dim=0) for param in sampled_parameters_zipped
                )
            else:
                sampled_parameters = None

            x_distorted = tree_cat(x_distorted_list, dim=0)
            if x_org_list[0] is None:
                x_org = None
                masked_gt = None
            else:
                x_org = torch.cat(x_org_list, dim=0)
                masked_gt = torch.cat(masked_gt_list, dim=0)

            if mask_list[0] is None:
                mask = None
            else:
                mask = torch.cat(mask_list, dim=0)
            foreground_count = torch.stack(foreground_count_list, dim=0).sum(dim=0)
            total_count = np.stack(total_count_list, axis=0).sum(axis=0)
            resulting_first_dim = sum(
                event_shape[0] for event_shape in event_shape_list
            )
            resulting_other_dims = event_shape_list[0][1:]

            event_shape = resulting_first_dim, *resulting_other_dims

            return (
                x_distorted,
                x_org,
                parameters,
                sampled_parameters,
                mask,
                masked_gt,
                foreground_count,
                total_count,
                event_shape,
            )

    def base_step(
        self,
        batch: tuple[Any, ...],
        eval: bool = False,
        eval_sampling: bool = False,
        subset: str | None = None,
        limit_storage_capacity: bool = True,
        limit_gpu_resources: bool = True,
        limit_execution_time: bool = True,
        entropy_evaluation_samples: int = 0,
        limit_param_variations: bool = True,
        inner_max_chunk_size: int | None = None,
        disable_tqdm: bool = False,
        direction_dist_sample: bool = False,
        random_dist_sample: bool = False,
        reused_seed: int | None = None,
        fallback_svd_rotation: bool = False,
        fallback_log_prob_value: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, Any],
        dict[str, Any],
        dict[str, Any] | None,
        dict[str, Any] | None,
    ]:
        """Perform a complete training/evaluation step.

        Args:
            batch: Input batch.
            eval: Whether in evaluation mode.
            eval_sampling: Whether to use sampling for evaluation.
            subset: Dataset subset name for logging.
            limit_storage_capacity: Whether to limit storage usage.
            limit_gpu_resources: Whether to limit GPU memory.
            limit_execution_time: Whether to limit execution time.
            entropy_evaluation_samples: Number of samples for entropy evaluation.
            limit_param_variations: Whether to limit parameter variations.
            inner_max_chunk_size: Maximum chunk size for inner splitting.
            disable_tqdm: Whether to disable progress bars.
            direction_dist_sample: Whether to sample directions.
            random_dist_sample: Whether to use random distribution samples.

        Returns:
            Tuple of (objective, log, parameter_names, large_infos, efficient_association_dict).
        """
        portion_dict = self.loss_portions

        distribution_description_dict = get_available_distributions(
            self.model.parameterset_description
        )

        (
            x_distorted,
            x_org,
            parameters,
            sampled_parameters,
            mask,
            masked_gt,
            foreground_count,
            total_count,
            event_shape,
        ) = self.inner_multi_step(
            batch,
            eval=eval,
            eval_sampling=eval_sampling,
            inner_max_chunk_size=inner_max_chunk_size,
            disable_tqdm=disable_tqdm,
            reused_seed=reused_seed,
        )

        angles_dict = {}
        eigenvalues_dict = {}
        inference_distribution_parameter_dict = {}
        mixture_distribution_parameter_dict = {}

        with torch.no_grad():
            if eval or eval_sampling:

                inference_distribution_description = get_available_distributions(
                    self.model.parameterset_description
                ).get(self.model.distribution)
                inference_sampling_distribution_description = (
                    get_available_distributions(
                        self.model.parameterset_description
                    ).get(self.model.mixture_distribution)
                )

                eval_func = inference_distribution_description.get_evaluation_function()
                (
                    inference_distribution_parameter_dict,
                    mixture_distribution_parameter_dict,
                    mean_predictions,
                    parameter_infos,
                    distribution_analysis,
                    eigenvalues_dict,
                    angles_dict,
                    parameter_names,
                    save_distribution_parameters,
                    efficient_base_dict,
                    efficient_association_dict,
                ) = eval_func(
                    parameters,
                    mask,
                    self.svd_keep_top,
                    sampled_masked_prediction_parts=(
                        sampled_parameters if eval_sampling else None
                    ),
                    limit_storage_capacity=limit_storage_capacity,
                    limit_execution_time=limit_execution_time,
                    limit_gpu_resources=limit_gpu_resources,
                    limit_param_variations=limit_param_variations,
                    default_n_samples=self.eval_samples,
                )

                analyse_large_keys = {
                    key
                    for key, recipe in parameter_names.items()
                    if getattr(recipe, "analyze_large", False)
                }

                def get_nll_and_entropy_closure(
                    distribution_description,
                    distribution_parameters,
                    parameter_infos,
                    analyse_samples=False,
                ):
                    return get_nll_and_entropy(
                        distribution_description,
                        distribution_parameters,
                        x_org,
                        parameter_infos=parameter_infos,
                        data_shape=event_shape,
                        foreground_count=foreground_count,
                        total_count=total_count,
                        full_entropy_evaluation=not limit_execution_time
                        and entropy_evaluation_samples,
                        return_divergence=not limit_storage_capacity
                        and entropy_evaluation_samples
                        and not limit_execution_time,
                        fallback_svd_rotation=fallback_svd_rotation,
                        mc_samples=entropy_evaluation_samples,
                        sample_sigmas=self.dist_sample_sigmas,
                        sample_direction_max=(
                            self.dist_sample_direction_max
                            if not limit_storage_capacity
                            and direction_dist_sample
                            and analyse_samples
                            else 0
                        ),
                        random_samples=(
                            self.random_dist_samples
                            if not limit_storage_capacity
                            and random_dist_sample
                            and analyse_samples
                            else 0
                        ),
                    )

                    # print(
                    #     "closure",
                    #     masked_gt.min(),
                    #     masked_gt.max(),
                    #     distribution_parameters[0].min(),
                    #     distribution_parameters[0].max(),
                    #     distribution_parameters[1].min(),
                    #     distribution_parameters[1].max(),
                    # )

                    # d.update(
                    #     self.nppc_extended_loss(
                    #         distribution_parameters, masked_gt, mask
                    #     )[1]
                    # )

                    # print(d["reconst_err"])
                    # return d

                nll_entropy_dict_dict = {
                    key: get_nll_and_entropy_closure(
                        inference_distribution_description,
                        value,
                        parameter_infos.get(key, {}),
                        analyse_samples=key in analyse_large_keys,
                    )
                    for key, value in inference_distribution_parameter_dict.items()
                }

                inference_distribution_parameter_dict = {
                    k: v
                    for k, v in inference_distribution_parameter_dict.items()
                    if k in save_distribution_parameters
                }

                nll_entropy_dict_dict.update(
                    {
                        key: get_nll_and_entropy_closure(
                            inference_sampling_distribution_description,
                            value,
                            parameter_infos.get(key, {}),
                        )
                        for key, value in mixture_distribution_parameter_dict.items()
                    }
                )

                mixture_distribution_parameter_dict = {
                    k: v
                    for k, v in mixture_distribution_parameter_dict.items()
                    if k in save_distribution_parameters
                }

                flat_nll_entropy_dict = {
                    f"{key}_{subkey}": value
                    for key, nll_entropy_dict in nll_entropy_dict_dict.items()
                    for subkey, value in nll_entropy_dict.items()
                    if "divergence" not in subkey
                }

                flat_divergence_dict = {
                    f"{key}_{subkey}": value
                    for key, nll_entropy_dict in nll_entropy_dict_dict.items()
                    for subkey, value in nll_entropy_dict.items()
                    if "divergence" in subkey
                }

                if masked_gt is None:
                    metrics_dict = {}
                else:
                    metrics_dict = {
                        f"{key}_{subkey}": value
                        for key, mean_prediction in mean_predictions.items()
                        for subkey, value in ChainMap(
                            self.model.data_module.eval_metrics(
                                mean_prediction, masked_gt, mask, subset=subset
                            ),
                            base_metrics(mean_prediction, masked_gt, mask),
                        ).items()
                    }

            else:
                distribution_analysis = {}
                flat_nll_entropy_dict = {}
                flat_divergence_dict = {}
                parameter_names = {}
                metrics_dict = {}

        def calculate_neg_log_likelihood(distribution_name: str) -> torch.Tensor:
            try:
                return self.model.parameterset_description.mask_log_prob_correction(
                    -distribution_description_dict[distribution_name]
                    .create_distribution(
                        *parameters,
                        data_shape=event_shape,
                        fallback_svd_rotation=fallback_svd_rotation,
                    )
                    .log_prob(x_org),
                    foreground_count,
                    total_count,
                )
            except torch._C._LinAlgError as e:
                error = e
                print(
                    f"Error calculating neg log likelihood for {distribution_name}: {e}"
                )
            if fallback_log_prob_value is None:
                raise error
            else:
                return distribution_description_dict[
                    distribution_name
                ].fallback_log_prob(
                    *parameters,
                    data_shape=event_shape,
                    fallback_value=fallback_log_prob_value,
                )

        neg_log_likelihood_dict = (
            {}
            if x_org is None
            else {
                distribution_name: calculate_neg_log_likelihood(distribution_name)
                for distribution_name in portion_dict.keys()
                if distribution_name in distribution_description_dict
            }
        )

        neg_log_likelihood_loss_dict = {
            key: (value / foreground_count).mean()
            for key, value in neg_log_likelihood_dict.items()
        }

        orig_mask = self.model.parameterset_description.mask
        mask = (
            mask
            if mask is not None
            else (None if orig_mask is None else orig_mask.type(x_org.dtype))
        )

        if self.model.parameterset_description.meta_sampling:
            nppc_loss_dict, analysis_dict_separate = torch.vmap(
                self.nppc_extended_loss, in_dims=(1, None, None), out_dims=(0, 1)
            )(parameters, masked_gt, mask)

            ensemble_average_parameters = tuple(p.mean(1) for p in parameters)

            _, analysis_dict_joint = self.nppc_extended_loss(
                ensemble_average_parameters, masked_gt, mask
            )

            analysis_dict = {
                **{k + "_ensemble": v for k, v in analysis_dict_separate.items()},
                **analysis_dict_joint,
            }

        else:
            nppc_loss_dict, analysis_dict = self.nppc_extended_loss(
                parameters, masked_gt, mask
            )

        kl_loss_raw = self.model.kl_loss()
        factor = len(tree_first_level(x_distorted)) / len(self.train_set)
        kl_loss = kl_loss_raw * factor
        loss_dict = {
            **neg_log_likelihood_loss_dict,
            **nppc_loss_dict,
            "kl_loss": kl_loss,
        }

        if x_org is None:
            factor_objectives = {}
            objective = torch.tensor(0.0, device=tree_first_level(x_distorted).device)
        else:
            factor_objectives = {
                key: value * loss_dict[key] for key, value in portion_dict.items()
            }

            assert fallback_log_prob_value is not None or all(
                not torch.isnan(value) and not torch.isinf(value)
                for value in factor_objectives.values()
            ), f"NaN/Inf in factor objectives: {factor_objectives}, loss_dict: {loss_dict}, portion_dict: {portion_dict}"

            objective = sum(factor_objectives.values())

        x_restored, *_ = parameters

        ## Store log
        ## ---------
        log = dict(objective=objective.detach().unsqueeze(0))

        first_x_distorted = tree_first_level(x_distorted)
        batch_logs = {
            "batch_size": torch.tensor(
                [len(first_x_distorted)], device=first_x_distorted.device
            ),
            "x_distorted": x_distorted,
        }
        if x_org is not None:
            batch_logs["x_org"] = x_org
        if mask is not None:
            batch_logs["mask"] = repeat(
                mask, "... -> b ...", b=len(first_x_distorted)
            )
        log.update(batch_logs)

        # log.update({key: value.detach() for key, value in loss_dict.items()})
        log.update({key: value.detach() for key, value in analysis_dict.items()})

        log.update(
            **{
                f"{key}_analysis": value.detach()
                for key, value in distribution_analysis.items()
            }
        )

        log.update(
            **{
                f"loss_{key}_factor": torch.full_like(
                    objective.detach(), value
                ).unsqueeze(0)
                for key, value in portion_dict.items()
            }
        )
        log.update(
            **{
                f"loss_{key}_objective": loss_dict.get(key, torch.tensor(torch.nan))
                .detach()
                .unsqueeze(0)
                for key in portion_dict.keys()
            }
        )

        log.update(
            **{
                f"loss_{key}_factored_objective": value.detach().unsqueeze(0)
                for key, value in factor_objectives.items()
            }
        )

        log.update(
            **{
                f"loss_{key}_nll": value.detach()
                for key, value in neg_log_likelihood_dict.items()
            }
        )

        log.update(**flat_nll_entropy_dict)
        log.update(
            **{key + "_angles": value.detach() for key, value in angles_dict.items()}
        )
        log.update(**metrics_dict)
        eigenvalues_dict = {
            key + "_eigenvalues": value.detach()
            for key, value in eigenvalues_dict.items()
        }

        if not limit_storage_capacity:
            large_infos = {
                "x_distorted": x_distorted,
                "efficient_base": efficient_base_dict,
                "distribution_parameters": inference_distribution_parameter_dict,
                "mixture_distribution_parameters": mixture_distribution_parameter_dict,
                "divergence": flat_divergence_dict,
                "eigenvalues": eigenvalues_dict,
                "foreground_count": np.array([foreground_count.item()]),
                "total_count": np.array([total_count]),
                "event_shape": np.array([event_shape]),
                "batch_size": np.array([len(tree_first_level(x_distorted))]),
            }
            if x_org is not None:
                large_infos["x_org"] = x_org.detach()
            if masked_gt is not None:
                large_infos["masked_gt"] = masked_gt.detach()
            if mask is not None:
                large_infos["mask"] = mask.detach()

            large_infos = move_to_device(large_infos, "cpu", detach=True)

            return (
                objective,
                log,
                parameter_names,
                large_infos,
                efficient_association_dict,
            )
        else:
            return objective, log, parameter_names

    def chunked_step(
        self,
        batch: tuple[Any, ...],
        *,
        limit_storage_capacity: bool = True,
        disable_tqdm: bool = False,
        reused_seed: int | None = None,
        do_backward: bool = False,
        return_logs: bool = False,
        max_chunk_size: int | None = None,
        inner_chunks: bool = False,
        remove_large_keys: bool = True,
        num_chunks_to_move: int = 32,
        fallback_svd_rotation: bool | None = None,
        fallback_log_prob_value: torch.Tensor | None = None,
        **kwargs,
    ):

        outer_chunk_size = None if inner_chunks else max_chunk_size
        inner_chunk_size = max_chunk_size if inner_chunks else None
        outer_reused_seed = None if inner_chunks else reused_seed
        inner_reused_seed = reused_seed if inner_chunks else None
        device = None
        with utils.EncapsulatedRandomState(outer_reused_seed):
            splitted_batch = self.split_batch(batch, outer_chunk_size)
            n_chunks = len(splitted_batch)

            if len(splitted_batch) > self.model.ddp.size:
                splitted_batch = tqdm.tqdm(
                    splitted_batch,
                    dynamic_ncols=True,
                    leave=False,
                    disable=disable_tqdm,
                )

            logs = []
            large_infos_list = []
            nan_counter = 0
            efficient_association_dict = None
            objective_sum = torch.tensor(0.0, device=self.model.device)
            for i_chunk, chunk in enumerate(splitted_batch):
                last_part = i_chunk == n_chunks - 1
                with self.model.net.set_ddp_sync(last_part), torch.set_grad_enabled(
                    do_backward
                ):
                    objective, log, parameter_names, *optional_large_infos = (
                        self.base_step(
                            chunk,
                            fallback_log_prob_value=(
                                None
                                if do_backward
                                else (
                                    self.fallback_log_prob_value
                                    if fallback_log_prob_value is None
                                    else fallback_log_prob_value
                                )
                            ),
                            fallback_svd_rotation=(
                                self.fallback_svd_rotation
                                if fallback_svd_rotation is None
                                else fallback_svd_rotation
                            ),
                            inner_max_chunk_size=inner_chunk_size,
                            reused_seed=inner_reused_seed,
                            disable_tqdm=disable_tqdm,
                            limit_storage_capacity=limit_storage_capacity,
                            **kwargs,
                        )
                    )
                    objective = objective / n_chunks
                    objective_sum += objective
                if do_backward:
                    objective.backward()

                    bias_gradients = {
                        f"{key}_grad": grad.mean().unsqueeze(0)
                        for key, grad in self.model.net.net.get_bias_gradient().items()
                    }
                    if any(torch.isnan(grad) for grad in bias_gradients.values()):
                        nan_counter += 1

                    log.update(bias_gradients)

                if not limit_storage_capacity:
                    large_infos, efficient_association_dict = optional_large_infos
                    large_infos_list.append(large_infos)

                if remove_large_keys:
                    log = {
                        key: val
                        for key, val in log.items()
                        if not self.is_large_key(key)
                    }

                if return_logs:
                    logs.append(log)

                    if (
                        num_chunks_to_move is not None
                        and n_chunks > self.model.ddp.size
                        and (i_chunk + 1) % num_chunks_to_move == 0
                    ):
                        device = "cpu"
                        logs = [tree_cat(move_to_device(logs, device, detach=True))]

            logs = tree_cat(move_to_device(logs, device, detach=True))
            logs = None if logs is None else self.combine_batch_logs(logs)

            if return_logs and do_backward:
                log["nan_counter"] = torch.tensor([nan_counter], dtype=torch.int32)
            return (
                objective_sum,
                nan_counter,
                logs,
                tree_cat(move_to_device(large_infos_list, "cpu", detach=True)),
                efficient_association_dict,
                parameter_names,
            )

    def benchmark(
        self,
        eval_samples: bool | int = False,
        info: bool = False,
        dataset_name: str = "valid_set",
        log_results: bool = True,
        indices: np.ndarray | None = None,
        relative_indices: np.ndarray | None = None,
        limit_large_count: int = 128,
        limit_gpu_resources: bool = True,
        limit_storage_capacity: bool = True,
        limit_execution_time: bool = True,
        entropy_evaluation_samples: int = 0,
        limit_param_variations: bool = True,
        shuffle: bool = True,
        direction_dist_sample: bool = False,
        random_dist_sample: bool = False,
        reused_seed: int | None = None,
        disable_tqdm: bool = False,
    ) -> tuple[float, dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        """Benchmark model on a dataset subset.

        Args:
            eval_samples: Whether/how many samples to use.
            info: Whether to include additional info.
            dataset_name: Name of dataset subset.
            log_results: Whether to log results.
            indices: Optional specific indices to evaluate.
            relative_indices: Optional relative indices.
            limit_large_count: Maximum count for large data.
            limit_gpu_resources: Whether to limit GPU memory.
            limit_storage_capacity: Whether to limit storage.
            limit_execution_time: Whether to limit execution time.
            entropy_evaluation_samples: Number of samples for entropy.
            limit_param_variations: Whether to limit parameter variations.
            shuffle: Whether to shuffle dataset.
            direction_dist_sample: Whether to sample directions.
            random_dist_sample: Whether to use random samples.
            reused_seed: If set, use this seed for EncapsulatedRandomState to ensure
                         all chunks use the same random state.

        Returns:
            Tuple of (score, log, large_infos, parameter_names).
        """
        dataset = self.model.data_module.get_subset(dataset_name, info)
        unchanged = True
        if not indices:
            # pylint: disable=no-member
            if shuffle:
                indices = np.random.RandomState(42).permutation(
                    len(dataset)
                )  # pylint: disable=no-member
                unchanged = False
            else:
                indices = np.arange(len(dataset))
            if relative_indices is not None:
                unchanged = False
                indices = indices[relative_indices]
            indices = indices[: self.max_benchmark_samples]
            if (
                self.max_benchmark_samples is not None
                and len(dataset) < self.max_benchmark_samples
            ):
                unchanged = False
        else:
            unchanged = False

        if not unchanged:
            dataset = torch.utils.data.Subset(dataset, indices)

        dataloader = self.model.data_module.get_dataloader(
            dataset=dataset,
            batch_size=self.benchmark_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            rank=self.model.ddp.rank,
            num_replicas=self.model.ddp.size,
            seed=42,
        )

        logs = []
        large_infos_list = []
        tbar = tqdm.tqdm(
            dataloader,
            dynamic_ncols=True,
            leave=False,
            disable=disable_tqdm or len(dataloader) <= 1,
        )

        for idx, batch in enumerate(tbar):
            if info:
                batch, extra = batch

            (
                objective,
                nan_counter,
                log,
                large_infos,
                efficient_association_dict,
                parameter_names,
            ) = self.chunked_step(
                batch,
                do_backward=False,
                eval=True,
                eval_sampling=eval_samples,
                subset=dataset_name,
                limit_gpu_resources=limit_gpu_resources,
                limit_execution_time=limit_execution_time,
                entropy_evaluation_samples=entropy_evaluation_samples,
                limit_param_variations=limit_param_variations,
                direction_dist_sample=direction_dist_sample,
                random_dist_sample=random_dist_sample,
                limit_storage_capacity=limit_storage_capacity,
                disable_tqdm=disable_tqdm,
                reused_seed=reused_seed,
                return_logs=True,
                max_chunk_size=self.max_chunk_size,
                inner_chunks=False,
                remove_large_keys=limit_large_count is not None
                and idx >= limit_large_count,
                # num_chunks_to_move=num_chunks_to_move,
            )

            if info:
                log["info"] = extra

            logs.append(log)
            large_infos_list.append(move_to_device(large_infos, "cpu", detach=True))
            large_infos = None

        log = tree_cat(logs, ignore_shape=True, fill_missing=torch.nan)
        log["indices"] = indices

        log = self.limit_large_logs(log, limit_large_count)

        if log_results:
            self.log_batch(log, dataset_name)

        if limit_storage_capacity:
            large_infos = None
        else:
            large_infos = tree_cat(large_infos_list, ignore_short=True)

            distribution_parameters = large_infos["distribution_parameters"]
            efficient_base_dict = large_infos["efficient_base"]

            def optionally_replace_parameter(param_name, param):
                if param_name in efficient_association_dict:
                    name, count = efficient_association_dict[param_name]
                    new_param = efficient_base_dict[name][:, :count]
                    assert torch.equal(param, new_param)
                    return new_param
                else:
                    return param

            distribution_parameters = {
                name: tuple(
                    optionally_replace_parameter(param_name, param)
                    for param_name, param in zip(
                        parameter_names[name], parameters, strict=True
                    )
                )
                for name, parameters in distribution_parameters.items()
            }

        score = log.get("err_mse", torch.zeros(())).mean().item()
        log = move_to_device(log, "cpu", detach=True)
        return score, log, large_infos, parameter_names

    @staticmethod
    def get_default_dict(
        logs: list[dict[str, Any]], device: str | torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        """Create default dictionary with NaN/invalid values from log structure.

        Args:
            logs: List of log dictionaries.
            device: Device for tensors.

        Returns:
            Dictionary with default tensor values.
        """
        single_dict = {
            key: value
            for log in logs
            for key, value in log.items()
            if value is not None
        }

        return tree_map(
            lambda value: torch.full_like(
                value, torch.nan if value.dtype.is_floating_point else -1, device=device
            ),
            single_dict,
        )

    @staticmethod
    def endswith_any(key: str, suffixes: tuple[str, ...] | list[str]) -> bool:
        """Check if key ends with any of the given suffixes.

        Args:
            key: String to check.
            suffixes: Suffixes to check against.

        Returns:
            True if key ends with any suffix.
        """
        return any(key.endswith(suffix) for suffix in suffixes)

    @staticmethod
    def is_batch_key(key: str) -> bool:
        return (
            key in ("objective",)
            or key.endswith("_grad")
            or key.endswith("_factor")
            or key.endswith("_objective")
            or key.endswith("_factored_objective")
        )

    @staticmethod
    def is_large_key(key: str) -> bool:
        large_keys = {
            "x_org",
            "x_distorted",
            "mask",
        }

        predicted_large_keys = [
            "x_restored",
            "w_mat",
            "diag_w_mat",
            "diag_joint",
            "d",
            "w_norms",
            "second_moment_mse",
            "err_proj",
        ]
        large_keys.update(predicted_large_keys)
        large_keys.update(f"{key}_ensemble" for key in predicted_large_keys)

        return (
            key in large_keys or key.endswith("_samples") or key.endswith("_max_angles")
        )

    @staticmethod
    def limit_large_logs(
        log: dict[str, torch.Tensor], limit_large_count: int | None
    ) -> dict[str, torch.Tensor]:
        if limit_large_count is None:
            return log
        return {
            key: value[:limit_large_count] if JointTrainer.is_large_key(key) else value
            for key, value in log.items()
        }

    @staticmethod
    def combine_batch_logs(log: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Combine logs from multiple batches.

        Args:
            log: Log dictionary.

        Returns:
            Combined log dictionary.
        """
        weights = log["batch_size"].float()
        batch_size = log["batch_size"].sum(0, keepdim=True)
        weights /= batch_size  # .sum() # ?

        update_log = {
            key: (log[key] * weights).sum(0, keepdim=True)
            for key in log.keys()
            if key in ("objective",)
            or key.endswith("_grad")
            or key.endswith("_factor")
            or key.endswith("_objective")
            or key.endswith("_factored_objective")
        }

        return {**log, **update_log, "batch_size": batch_size}

    def init_training_data(self) -> dict[str, Any]:
        """Initialize training data structures for logging and visualization.

        Returns:
            Dictionary containing training data structures.
        """
        model = self.model

        if "training_data" in model.extra_data:
            training_data = model.extra_data["training_data"]
        else:
            training_data = {}

            training_data["general"] = {}

            ## Prepare running logs
            ## --------------------
            training_data["logs"] = defaultdict(list)

            ## Prepare summary
            ## ---------------
            batch = self.fixed_batch
            with utils.EncapsulatedRandomState(self.eval_subset_seed):
                x_distorted, x_org, mask = model.process_batch(batch)
            try:
                summary = torchinfo.summary(
                    model.net.net,
                    input_data=(tree_map(lambda x: x[:1], x_distorted),),
                    depth=10,
                    verbose=0,
                    device=model.device,
                )
                # summary.formatting.verbose = 2
                summary = str(summary)
            except Exception as e:
                summary = str(e)
            training_data["summary"] = summary

            ## Prepare images
            ## --------------
            training_data["imgs"] = {}

            titles = ("Train Subset", "Valid Subset", "Valid Set")
            layout_kwargs = dict(
                xaxis_title="step",
                height=400,
                width=550,
                margin=dict(t=0, b=20, l=20, r=0),
            )

            for field, batch_list in self.eval_batches.items():

                output_dir = self.output_folder / field
                output_dir.mkdir(parents=True, exist_ok=True)

                with utils.EncapsulatedRandomState(self.eval_subset_seed):
                    processed_batches = [
                        model.process_batch(batch) for batch in batch_list
                    ]

                x_distorted, x_org, mask = tree_cat(
                    processed_batches, dim=0, ignore_shape=True
                )

                x_distorted_viz = self.distortion.visualize_distorted(
                    field, x_distorted, mask
                )

                mask_viz = self.distortion.visualize_mask(
                    field,
                    x_distorted,
                    x_org,
                    mask,
                )
                x_org_viz = self.distortion.visualize_restored(field, x_org, mask)

                extras_viz = self.distortion.visualize_extras(
                    field, device=model.device
                )

                batch_imgs = []
                batch_names = []

                if x_distorted_viz is not None:
                    batch_imgs.extend(x_distorted_viz)
                    batch_names.extend(
                        utils.make_name_list(
                            "distorted",
                            x_distorted_viz,
                            channel_names=self.distortion.name_visualization_distorted,
                        )
                    )
                if mask_viz is not None:
                    batch_imgs.extend(mask_viz)
                    batch_names.extend(
                        utils.make_name_list(
                            "mask",
                            mask_viz,
                            channel_names=self.distortion.name_visualization_mask,
                        )
                    )

                if extras_viz is not None:
                    batch_imgs.extend(extras_viz)
                    batch_names.extend(
                        utils.make_name_list(
                            "extras",
                            extras_viz,
                            channel_names=self.distortion.name_visualization_extras,
                        )
                    )
                if x_org_viz is not None:
                    batch_imgs.extend(x_org_viz)
                    batch_names.extend(
                        utils.make_name_list(
                            "gt",
                            x_org_viz,
                            channel_names=self.distortion.name_visualization_restored,
                        )
                    )

                if batch_imgs:
                    batch_img = utils.imgs_to_grid(
                        utils.sample_to_width(torch.stack(batch_imgs), width=780)
                    )

                    title_img = utils.make_vertical_title_img(batch_names, batch_imgs)
                    batch_img = torch.concat((title_img, batch_img), dim=-1)

                    training_data["imgs"][f"fix_batch_{field}"] = batch_img

            ## Prepare figures
            ## ---------------
            training_data["figs"] = {}

            lr_titles = ["model"]
            training_data["figs"]["lr"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title)
                    for title in lr_titles
                ],
                layout=go.Layout(yaxis_title="lr", yaxis_type="log", **layout_kwargs),
            )

            training_data["figs"]["objective"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title) for title in titles
                ],
                layout=go.Layout(yaxis_title="Objective", **layout_kwargs),
            )

            training_data["figs"]["grad"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=parameter_name)
                    for parameter_name in self.model.parameterset_description.parameter_names
                ],
                layout=go.Layout(yaxis_title="Gradient Contribution", **layout_kwargs),
            )

            training_data["figs"]["err_rmse"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title) for title in titles
                ],
                layout=go.Layout(yaxis_title="Error RMSE", **layout_kwargs),
            )

            training_data["figs"]["err_mae"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title) for title in titles
                ],
                layout=go.Layout(yaxis_title="Error MAE", **layout_kwargs),
            )
            training_data["figs"]["err_mse"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title) for title in titles
                ],
                layout=go.Layout(yaxis_title="Error MSE", **layout_kwargs),
            )

            training_data["figs"]["reconst_err"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title) for title in titles
                ],
                layout=go.Layout(yaxis_title="Reconstruction Error", **layout_kwargs),
            )

            training_data["figs"]["second_moment_mse"] = go.Figure(
                data=[
                    go.Scatter(mode="lines", x=[], y=[], name=title) for title in titles
                ],
                layout=go.Layout(yaxis_title="Second Moment", **layout_kwargs),
            )

            for field in ("train_subset", "valid_subset"):
                training_data["figs"][f"err_proj_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=str(i))
                        for i in range(model.n_dirs)
                    ],
                    layout=go.Layout(
                        yaxis_title=f"Error proj. {field}", **layout_kwargs
                    ),
                )
                training_data["figs"][f"w_norms_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=str(i))
                        for i in range(model.n_dirs)
                    ],
                    layout=go.Layout(yaxis_title=f"W norms {field}", **layout_kwargs),
                )
                training_data["figs"][f"singular_values_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=str(i))
                        for i in range(model.n_dirs)
                    ],
                    layout=go.Layout(
                        yaxis=dict(type="log", title=f"Singular values {field}"),
                        # yaxis_title=f"Singular values {field}",
                        **layout_kwargs,
                    ),
                )
                training_data["figs"][f"factor_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=name)
                        for name in self.loss_portions.keys()
                    ],
                    layout=go.Layout(yaxis_title=f"factors {field}", **layout_kwargs),
                )

                training_data["figs"][f"objective_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=name)
                        for name in self.loss_portions.keys()
                    ],
                    layout=go.Layout(yaxis_title=f"objective {field}", **layout_kwargs),
                )

                training_data["figs"][f"factored_objective_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=name)
                        for name in self.loss_portions.keys()
                    ],
                    layout=go.Layout(
                        yaxis_title=f"factored objective {field}", **layout_kwargs
                    ),
                )

                joint_keys = set(self.loss_portions.keys()).intersection(
                    get_available_distributions(
                        self.model.parameterset_description
                    ).keys()
                )

                training_data["figs"][f"nll_{field}"] = go.Figure(
                    data=[
                        go.Scatter(mode="lines", x=[], y=[], name=name)
                        for name in joint_keys
                    ],
                    layout=go.Layout(yaxis_title=f"nll {field}", **layout_kwargs),
                )

        return training_data

    def log_batch(self, log: dict[str, Any], field: str) -> None:
        """Log batch results and update visualizations.

        Args:
            log: Log dictionary with batch results.
            field: Dataset subset name (e.g., 'train_subset', 'valid_subset').
        """
        model = self.model

        ## Prepare data
        ## ------------
        step = model.net.step
        lr = model.net.lr

        x_org = log.get("x_org")
        x_restored = log["x_restored"]
        w_mat = log.get("w_mat")
        diag_w_mat = log.get("diag_w_mat")
        diag_joint = log.get("diag_joint")
        mask = log.get("mask")
        d = log.get("d")
        objective = log["objective"]

        if x_org is None:
            error_flat = None
        elif isinstance(x_org, list):
            error_flat = [
                x_org_i - x_restored_i
                for x_org_i, x_restored_i in zip(x_org, x_restored, strict=True)
            ]
        else:
            error_flat = x_org - x_restored

        x_restored_viz = self.distortion.visualize_restored(field, x_restored, mask)
        if error_flat is not None:
            err_viz = self.distortion.visualize_offset(field, error_flat, mask)
        else:
            err_viz = None

        if diag_joint is not None:
            diag_joint_viz = self.distortion.visualize_uncertainty(
                field, diag_joint, mask
            )
        else:
            diag_joint_viz = None
        if d is not None:
            d_viz = self.distortion.visualize_uncertainty(field, d, mask)
        else:
            d_viz = None
        if diag_w_mat is not None:
            diag_w_mat_viz = self.distortion.visualize_uncertainty(
                field, diag_w_mat, mask
            )
        else:
            diag_w_mat_viz = None
        if w_mat is not None:
            w_mat_viz, singular_values = (
                self.distortion.visualize_rotated_uncertainty_factors(
                    field, w_mat, mask
                )
            )
        else:
            w_mat_viz = None
            singular_values = None

        raw_recon_imgs = []
        raw_recon_names = []
        if x_restored_viz is not None:
            raw_recon_imgs.extend(x_restored_viz)
            raw_recon_names.extend(
                utils.make_name_list(
                    f"restored",
                    x_restored_viz,
                    channel_names=self.distortion.name_visualization_restored,
                )
            )
        if err_viz is not None:
            raw_recon_imgs.extend(err_viz)
            raw_recon_names.extend(
                utils.make_name_list(
                    f"error",
                    err_viz,
                    channel_names=self.distortion.name_visualization_offset,
                )
            )
        if diag_joint_viz is not None and diag_joint_viz.numel():
            raw_recon_imgs.extend(diag_joint_viz)
            raw_recon_names.extend(
                utils.make_name_list(
                    f"diag_joint",
                    diag_joint_viz,
                    channel_names=self.distortion.name_visualization_uncertainty,
                )
            )
        if d_viz is not None and d_viz.numel():
            raw_recon_imgs.extend(d_viz)
            raw_recon_names.extend(
                utils.make_name_list(
                    f"diag",
                    d_viz,
                    channel_names=self.distortion.name_visualization_uncertainty,
                )
            )
        if diag_w_mat_viz is not None and diag_w_mat_viz.numel():
            raw_recon_imgs.extend(diag_w_mat_viz)
            raw_recon_names.extend(
                utils.make_name_list(
                    f"diag_factor",
                    diag_w_mat_viz,
                    channel_names=self.distortion.name_visualization_uncertainty,
                )
            )
        if w_mat_viz is not None and w_mat_viz.numel():
            raw_recon_imgs.extend(w_mat_viz)
            raw_recon_names.extend(
                utils.make_name_list(
                    f"factor",
                    w_mat_viz,
                    top_count=model.n_dirs,
                    channel_names=self.distortion.name_visualization_uncertainty_factors,
                )
            )

        if raw_recon_imgs:
            batch_img = utils.imgs_to_grid(
                utils.sample_to_width(torch.stack(raw_recon_imgs), width=780)
            )

            title_img = utils.make_vertical_title_img(raw_recon_names, raw_recon_imgs)
            batch_img = torch.concat((title_img, batch_img), dim=-1)

            model.training_data["imgs"][f"batch_{field}"] = batch_img

        ## Store log data
        ## --------------
        logs = model.training_data["logs"]
        logs[f"step_{field}"].append(step)

        if field not in ("train",):
            logs[f"lr_{field}"].append(lr)
            update_values = {}

        if x_org is not None and field != "train":
            dim = np.prod(model.x_shape)
            err_mse = log["err_mse"].mean().item()
            normalized_err_mse = err_mse / dim
            err_mae = log["err_mae"].mean().item()
            err_rmse = np.sqrt(err_mse)
            reconst_err = log["reconst_err"].mean().item()
            second_moment_mse = log["second_moment_mse"].mean().item()
            objective = objective.mean().item()
            err_proj_full = log["err_proj"]
            w_norms_full = log["w_norms"]

            update_values = {
                "err_rmse": err_rmse,
                "err_mae": err_mae,
                "reconst_err": reconst_err,
                "second_moment_mse": second_moment_mse,
                "objective": objective,
            }

            logs[f"objective_{field}"].append(objective)
            logs[f"err_rmse_{field}"].append(err_rmse)
            logs[f"err_mae_{field}"].append(err_mae)
            logs[f"err_mse_{field}"].append(normalized_err_mse)
            logs[f"reconst_err_{field}"].append(reconst_err)
            logs[f"second_moment_mse_{field}"].append(second_moment_mse)
            for k in range(model.n_dirs):
                logs[f"err_proj_square_{k}_{field}"].append(
                    err_proj_full[:, k].pow(2).mean().item()
                )
                logs[f"w_norms_square_{k}_{field}"].append(
                    w_norms_full[:, k].pow(2).mean().item()
                )
                if singular_values is not None:
                    logs[f"singular_values_{k}_{field}"].append(
                        singular_values[:, k].pow(2).mean().sqrt().item()
                    )

            entropy_keys = [key for key in log.keys() if key.endswith("_entropy")]
            angles_keys = [key for key in log.keys() if key.endswith("_angles")]
            nll_keys = [key for key in log.keys() if key.endswith("_nll")]
            objective_keys = [
                key
                for key in log.keys()
                if key.endswith("_factor")
                or key.endswith("_objective")
                or key.endswith("_factored_objective")
            ]
            for key in objective_keys:
                logs[f"{key}_{field}"].append(log[key].mean().item())

            for key in nll_keys:
                logs[f"{key}_batch_{field}"].append(log[key].mean().item())

            for key in entropy_keys + angles_keys + nll_keys:
                logs[f"{key}_{field}"].extend(log[key].cpu().tolist())

        if field not in ("train",):
            ## Update console message
            ## ----------------------
            self.status_msgs.set(
                field,
                f"{field}: step:{step:7d};"
                + ";  ".join(
                    f"{key}: {value:9.4g}"
                    for key, value in update_values.items()
                    if value is not None
                ),
            )

        figs = model.training_data["figs"]

        if field in ("train",):
            grad_keys = [key for key in log.keys() if key.endswith("_grad")]
            for key in grad_keys:
                logs[f"{key}_{field}"].append(log[key].item())

            for index, key in enumerate(grad_keys):
                figs["grad"].data[index].update(
                    x=logs[f"step_{field}"], y=logs[f"{key}_{field}"]
                )
            return

        logs = dict(logs)

        if field in ("train_subset",):
            values = [logs["lr_train_subset"]]

            for i, value in enumerate(values):
                figs["lr"].data[i].update(x=logs["step_train_subset"], y=value)

        if x_org is not None:
            for key in (
                "objective",
                "err_rmse",
                "err_mae",
                "err_mse",
                "reconst_err",
                "second_moment_mse",
            ):
                figs[key].data[
                    ("train_subset", "valid_subset", "valid_set").index(field)
                ].update(x=logs[f"step_{field}"], y=logs[f"{key}_{field}"])
            if field in ("train_subset", "valid_subset"):
                for k in range(model.n_dirs):
                    figs[f"err_proj_{field}"].data[k].update(
                        x=logs[f"step_{field}"], y=logs[f"err_proj_square_{k}_{field}"]
                    )
                    figs[f"w_norms_{field}"].data[k].update(
                        x=logs[f"step_{field}"], y=logs[f"w_norms_square_{k}_{field}"]
                    )
                    figs[f"singular_values_{field}"].data[k].update(
                        x=logs[f"step_{field}"], y=logs[f"singular_values_{k}_{field}"]
                    )

                for k, key in enumerate(self.loss_portions.keys()):
                    figs[f"factor_{field}"].data[k].update(
                        x=logs[f"step_{field}"], y=logs[f"loss_{key}_factor_{field}"]
                    )
                    figs[f"objective_{field}"].data[k].update(
                        x=logs[f"step_{field}"], y=logs[f"loss_{key}_objective_{field}"]
                    )

                    figs[f"factored_objective_{field}"].data[k].update(
                        x=logs[f"step_{field}"],
                        y=logs[f"loss_{key}_factored_objective_{field}"],
                    )

                joint_keys = set(self.loss_portions.keys()).intersection(
                    get_available_distributions(
                        self.model.parameterset_description
                    ).keys()
                )
                for k, key in enumerate(joint_keys):
                    figs[f"nll_{field}"].data[k].update(
                        x=logs[f"step_{field}"], y=logs[f"loss_{key}_nll_batch_{field}"]
                    )

    def log_html(self) -> None:
        """Generate and save HTML visualization dashboard."""
        if self.output_folder is not None:
            model = self.model

            data = dict(
                html=dict(
                    header="<br>\n".join(
                        model.training_data["header"]
                        + list(self.status_msgs.msgs.values())
                    ),
                ),
                text=dict(
                    now=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    network_summary=model.training_data["summary"],
                ),
                imgs={
                    key: utils.img_to_png_str(img)
                    for key, img in model.training_data["imgs"].items()
                },
                figs={
                    key: fig.to_plotly_json()
                    for key, fig in model.training_data["figs"].items()
                },
            )

            html = inspect.cleandoc(
                r"""
                <!DOCTYPE html>
                <html lang="en">

                <head>
                  <meta charset="utf-8" />
                  <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no"/>
                  <!--<meta http-equiv="refresh" content="30" />-->
                  <script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.1/plotly.min.js" integrity="sha512-R4Vz0/42Zw4rKUc8nc8TuKQGMtOMzCHxtXIFQoCB/fOT3q+L8f5l2s8n3CZsbJveMhoAV9yP8yWdj8vzwQx0hA==" crossorigin="anonymous" referrerpolicy="no-referrer"></script>
                  <style>
                    html {font-size: 16px; line-height: 1.25em;}
                    body {background-color: #ffffff;}
                    .page {max-width: 1600px; padding-right:15px; padding-left: 15px; margin: auto;}
                    .twoColumns {display: grid; grid-template-columns: repeat(auto-fit, minmax(750px, 1fr));}
                  </style>
                </head>

                <body>
                <div class="page">
                  <h1>Results</h1>

                  <div id=loading_block>
                    Loading ...
                  </div>

                  <div id=main_block style="display: none;">
                    <div>
                      <h2>Experiment details</h2>
                      <div id="data_header_html"></div>
                      Updated at: <span id="data_now_text"></span> (GMT)<br>
                    </div>

                    <div>
                      <h2>Training images</h2>
                      <div class="twoColumns">
                        <div><h3>train_subset images</h3><img id="data_fix_batch_train_subset_img"/><br><img id="data_batch_train_subset_img"/></div>
                        <div><h3>valid_subset images</h3><img id="data_fix_batch_valid_subset_img"/><br><img id="data_batch_valid_subset_img"/></div>
                      </div>
                    </div>

                    <div>
                      <h2>Training metrics</h2>
                      <div id="data_objective_fig" style="display:inline-block;"></div>
                      <div id="data_grad_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_err_rmse_fig" style="display:inline-block;"></div>
                      <div id="data_err_mae_fig" style="display:inline-block;"></div>
                      <div id="data_err_mse_fig" style="display:inline-block;"></div>
                      <div id="data_reconst_err_fig" style="display:inline-block;"></div>
                      <div id="data_second_moment_mse_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_err_proj_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_err_proj_valid_subset_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_singular_values_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_singular_values_valid_subset_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_w_norms_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_w_norms_valid_subset_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_lr_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_factor_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_factor_valid_subset_fig" style="display:inline-block;"></div>
                      <div id="data_objective_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_objective_valid_subset_fig" style="display:inline-block;"></div>
                      <div id="data_factored_objective_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_factored_objective_valid_subset_fig" style="display:inline-block;"></div>
                      <br>
                      <div id="data_nll_train_subset_fig" style="display:inline-block;"></div>
                      <div id="data_nll_valid_subset_fig" style="display:inline-block;"></div>
                    </div>

                    <div>
                      <h2>Network</h2>
                      <div id="data_network_summary_text" style="white-space:pre;"></div>
                    </div>
                  </div>
                </div>

                <script>
                  window.onload = (event) => {
            """
            )

            html += "\n\n" + "const data = " + json.dumps(data, indent=2) + ";\n\n"

            html += inspect.cleandoc(
                r"""
                    var el;
                    for (const key in data["html"]) {
                      el = document.getElementById("data_" + key + "_html");
                      if (el != null) {
                        el.innerHTML = data["html"][key];
                      }
                    }
                    for (const key in data["text"]) {
                      el = document.getElementById("data_" + key + "_text");
                      if (el != null) {
                        el.innerText = data["text"][key];
                      }
                    }
                    for (const key in data["imgs"]) {
                      el = document.getElementById("data_" + key + "_img");
                      if (el != null) {
                        el.src = "data:image/png;base64, " + data["imgs"][key];
                      }
                    }
                    for (const key in data["figs"]) {
                      el = document.getElementById("data_" + key + "_fig");
                      if (el != null) {
                        Plotly.newPlot(el, data["figs"][key]["data"], data["figs"][key]["layout"], {responsive: true});
                      }
                    }
                    document.getElementById("loading_block").style.display = "none";
                    document.getElementById("main_block").style.display = "block";
                  }
                </script>
                </body>
                </html>
            """
            )

            with open(self.output_folder / "index.html", "w", encoding="utf-8") as fid:
                fid.write(html)
