from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any
from typing_extensions import Self

import torch
import torch.nn as nn
from torch.utils.data import default_collate
import tqdm.auto as tqdm

from .. import utils
from .. import datasets
from ..datasets import augmentation
from ..datasets import distortion as distortion
from .. import networks
from ..distribution_training import (
    ParametersetDescription,
    DistributionParameter,
)
from .factory import get_model
from .wrappers import DistributionWrapper, SplitModelWrapper


class JointModel:
    """Joint probabilistic model for image restoration with uncertainty quantification.

    Combines a neural network backbone with distribution parameter prediction
    for probabilistic image restoration tasks.
    """

    def __init__(
        self,
        dataset: str,
        data_folder: str,
        distortion_type: str,
        net_type: str,
        img_size: int | None = None,
        store_dataset: bool = False,
        loss_type: str = "mse",
        n_dirs: int = 5,
        lr: float = 1e-4,
        # second_moment_loss_lambda=1e-1,
        # second_moment_loss_grace=200,
        weight_decay: float = 0.0,
        lr_step: float | None = None,
        scheduler_type: str = "cosine",
        steps: int | None = None,
        random_seed: int = 42,
        device: str | torch.device = "cpu",
        vi: bool = False,
        mcd: bool = False,
        fo: bool = False,
        ensemble_models: Sequence[Self] | None = None,
        split_model: bool = False,
        detach_split_model: bool = False,
        split_head: bool = False,
        base_model: Self | None = None,
        distribution: str = "lrd",
        gram_schmidt: bool = False,
        dropout_rate: float = 0.0,
        prior_factor: float = 0.1,
        posterior_init_factor: float = 0.1,
        compile_model: bool = False,
        trainset_name: str = "train_set",
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the joint model.

        Args:
            dataset: Dataset name ('mnist', 'celeba_hq_256', 'flying_chairs', etc.).
            data_folder: Path to data folder.
            distortion_type: Type of distortion ('denoising_1', 'inpainting_1', etc.).
            net_type: Network architecture type.
            img_size: Image size (for some datasets).
            store_dataset: Whether to store dataset in memory.
            loss_type: Loss function type.
            n_dirs: Number of directions for low-rank covariance.
            lr: Learning rate.
            weight_decay: Weight decay for optimizer.
            lr_step: Learning rate scheduler step/gamma parameter.
            scheduler_type: Scheduler type ("step", "cosine", or None).
            steps: Number of training steps for scheduler setup.
            random_seed: Random seed for reproducibility.
            device: Device to run on.
            vi: Whether to use Variational Inference.
            mcd: Whether to use Monte Carlo Dropout.
            fo: Whether to use Flipout.
            ensemble_models: Optional ensemble of pre-trained models.
            split_model: Whether to split model into pre-net and main net.
            detach_split_model: Whether to detach gradients from split model.
            split_head: Whether to split output head.
            base_model: Optional base model for split architecture.
            distribution: Distribution type ('lrd', 'd', 'm', 'lr').
            gram_schmidt: Whether to apply Gram-Schmidt to covariance factors.
            dropout_rate: Dropout probability.
            prior_factor: Prior factor for Bayesian layers.
            posterior_init_factor: Posterior initialization factor.
            compile_model: Whether to compile model with torch.compile.
            trainset_name: Name of training subset used for loaders/evaluation.
        """
        input_args = dict(
            data_folder=data_folder,
            dataset=dataset,
            distortion_type=distortion_type,
            net_type=net_type,
            img_size=img_size,
            loss_type=loss_type,
            n_dirs=n_dirs,
            lr=lr,
            split_model=split_model,
            detach_split_model=detach_split_model,
            split_head=split_head,
            # second_moment_loss_grace=second_moment_loss_grace,
            # second_moment_loss_lambda=second_moment_loss_lambda,
            weight_decay=weight_decay,
            random_seed=random_seed,
            vi=vi,
            mcd=mcd,
            fo=fo,
            distribution=distribution,
            gram_schmidt=gram_schmidt,
            dropout_rate=dropout_rate,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
            trainset_name=trainset_name,
            lr_step=lr_step,
            scheduler_type=scheduler_type,
            steps=steps,
            model_kwargs=model_kwargs,
        )

        self.device = device
        self.input_args = input_args
        self.ddp = utils.DDPManager()
        self.extra_data = {}
        self.ensemble_models = ensemble_models
        self.split_model = split_model
        self.base_model = base_model
        self.loss_type = loss_type
        self.n_dirs = n_dirs
        self.trainset_name = trainset_name

        # self.second_moment_loss_grace = second_moment_loss_grace
        # self.second_moment_loss_lambda = second_moment_loss_lambda

        ## Initializing random state
        ## -------------------------
        utils.set_random_seed(random_seed)

        ## Prepare datasets
        ## ----------------
        if dataset == "mnist":
            self.data_module = datasets.MNISTDataModule(
                dataset_path=data_folder,
                remove_labels=True,
                store_dataset=store_dataset,
                n_valid=10_000,
                device=self.device,
                remove_digits=None,
            )

        elif dataset == "celeba_hq_256":
            self.data_module = datasets.CelebAHQ256DataModule(
                img_size=img_size,
                dataset_path=data_folder,
                store_dataset=store_dataset,
                query=None,
            )

        elif dataset == "flying_chairs":
            self.data_module = datasets.FlyingChairsDataModule(
                dataset_path=data_folder,
                store_dataset=store_dataset,
            )

        elif dataset == "nyu_depth_v2":
            self.data_module = datasets.NYUDepthDataModule(
                dataset_path=data_folder,
            )

        elif dataset == "celeba_srflow":
            self.data_module = datasets.CelebASRFlowDataModule(
                dataset_path=data_folder, scale=8, store_dataset=store_dataset
            )

        else:
            raise Exception(f'Unsupported dataset: "{dataset}"')

        assert not (split_model and split_head)
        self.x_shape = self.data_module.shape
        mask = None

        ## Prepare distortion model
        ## ------------------------
        if distortion_type == "denoising_1":
            ## Adding noise with sigma=1 + clipping
            self.distortion_model = distortion.Denoising(noise_std=1.0, clip_noise=True)

        elif distortion_type == "inpainting_1":
            ## Inpainting all but the last 8 rows
            mask = distortion.gen_mask(
                self.x_shape, 0, self.x_shape[-2] - 9, 0, self.x_shape[-1]
            ).to(self.device)
            self.distortion_model = distortion.Inpainting(
                mask=mask, fill=self.data_module.output_mean
            ).to(self.device)

        elif distortion_type == "inpainting_2":
            ## Inpainting eyes in CelebA 256x256 images
            mask = distortion.gen_mask(self.x_shape, 80, 149, 40, 214).to(self.device)
            self.distortion_model = distortion.Inpainting(
                mask=mask, fill=self.data_module.output_mean
            ).to(self.device)

        elif distortion_type == "colorization_1":
            ## Removing color be averaging the color channels
            self.distortion_model = distortion.Colorization().to(self.device)

        elif distortion_type == "super_resolution_1":
            ## Upscaling by a factor of 2x
            self.distortion_model = distortion.SuperResolution(factor=2**1)

        elif distortion_type == "super_resolution_2":
            ## Upscaling by a factor of 4x
            self.distortion_model = distortion.SuperResolution(factor=2**2)

        elif distortion_type == "super_resolution_3":
            ## Upscaling by a factor of 8x
            self.distortion_model = distortion.SuperResolution(factor=2**3)

        elif distortion_type == "distorted_dataset":
            self.distortion_model = distortion.DistortedDataset(
                dataset=self.data_module
            )

        elif distortion_type == "augmented_distortion":
            self.distortion_model = augmentation.AugmentedDistortion(
                dataset=self.data_module
            )

        else:
            raise Exception(f'Unsupported distortion_type: "{distortion_type}"')

        dataloader = torch.utils.data.DataLoader(
            self.data_module.get_subset(self.trainset_name), batch_size=1
        )
        batch = next(iter(dataloader))
        x_distorted, x, _ = self.process_batch(batch)
        x = x[0]

        self.x_distorted_shape = x_distorted.shape[1:]
        self.naive_restore = self.distortion_model.naive_restore
        self.project = self.distortion_model.project

        mean_normalization = self.distortion_model.normalization

        if distribution == "lrd":
            self.distribution = "lrd"
            self.mixture_distribution = "mixlrd"
            self.parameterset_description = ParametersetDescription(
                "loc_lr_diag",
                (
                    DistributionParameter(
                        "loc",
                        [],
                        0,
                        normalization_name=mean_normalization,
                    ),
                    DistributionParameter(
                        "cov_factor",
                        [n_dirs],
                        0,
                        postprocessing_post_mask_flat_names=(
                            ["gram_schmidt"] if gram_schmidt else []
                        ),
                        normalization_name="linear",
                    ),
                    DistributionParameter(
                        "cov_diag",
                        [],
                        1,
                        postprocessing_pre_mask_flat_names=["ensure_diag_var"],
                        normalization_name="square",
                    ),
                ),
                0,
                self.x_shape[0],
                len(self.x_shape) - 1,
                False,
                affine_loc=self.data_module.output_mean,
                affine_scale=self.data_module.output_std,
                mask_log_prob_correction_name="masked_normal_log_prob_correction",
                mask_entropy_correction_name="masked_normal_entropy_correction",
                mask=mask.bool() if mask is not None else None,
            )
        elif distribution == "d":
            self.distribution = "d"
            self.mixture_distribution = "mixd"
            self.n_dirs = 0
            self.parameterset_description = ParametersetDescription(
                "loc_diag",
                (
                    DistributionParameter(
                        "mean",
                        [],
                        0,
                        normalization_name=mean_normalization,
                    ),
                    DistributionParameter(
                        "std",
                        [],
                        1,
                        postprocessing_pre_mask_flat_names=["ensure_diag_std"],
                        normalization_name="linear",
                    ),
                ),
                0,
                self.x_shape[0],
                len(self.x_shape) - 1,
                False,
                affine_loc=self.data_module.output_mean,
                affine_scale=self.data_module.output_std,
                mask_log_prob_correction_name="masked_normal_log_prob_correction",
                mask_entropy_correction_name="masked_normal_entropy_correction",
                mask=mask.bool() if mask is not None else None,
            )
        elif distribution == "m":
            self.distribution = "m"
            self.mixture_distribution = "mixm"
            self.n_dirs = 0
            self.parameterset_description = ParametersetDescription(
                "loc",
                (
                    DistributionParameter(
                        "mean",
                        [],
                        0,
                        normalization_name=mean_normalization,
                    ),
                ),
                0,
                self.x_shape[0],
                len(self.x_shape) - 1,
                False,
                affine_loc=self.data_module.output_mean,
                affine_scale=self.data_module.output_std,
                mask_log_prob_correction_name="masked_normal_log_prob_correction",
                mask_entropy_correction_name="masked_normal_entropy_correction",
                mask=mask.bool() if mask is not None else None,
            )
        elif distribution == "lr":
            self.distribution = "lr"
            self.mixture_distribution = "mixlr"
            self.parameterset_description = ParametersetDescription(
                "loc_lr",
                (
                    DistributionParameter(
                        "loc", [], 0, normalization_name=mean_normalization
                    ),
                    DistributionParameter(
                        "cov_factor",
                        [n_dirs],
                        0,
                        [],
                        ["gram_schmidt"],
                        normalization_name="linear",
                    ),
                ),
                0,
                self.x_shape[0],
                2,
                False,
                affine_loc=self.data_module.output_mean,
                affine_scale=self.data_module.output_std,
                mask_log_prob_correction_name="masked_normal_log_prob_correction",
                mask_entropy_correction_name="masked_normal_entropy_correction",
                mask=mask.bool() if mask is not None else None,
            )

        ## Set parametric model
        ## --------------------
        upscale_factor = self.x_shape[-1] // self.x_distorted_shape[-1]

        model_kwargs = dict(model_kwargs or {}) | dict(
            net_type=net_type,
            upscale_factor=upscale_factor,
            mcd=mcd,
            vi=vi,
            fo=fo,
            dropout_rate=dropout_rate,
            prior_factor=prior_factor,
            posterior_init_factor=posterior_init_factor,
        )

        if ensemble_models is not None:
            base_net = nn.ModuleList(
                [model.bayesian_net.net for model in ensemble_models]
            )
            bayesian_net = networks.BayesianSamplingWrapper(net=base_net)

            max_scale_factor = max(net.max_scale_factor for net in base_net)

            self.parameterset_description = dataclasses.replace(
                self.parameterset_description, meta_sampling=True
            )

        else:
            out_channels = self.parameterset_description.out_channels
            pre_net_out_channels = self.x_shape[0]
            pre_net_in_channels = in_channels = self.x_distorted_shape[0]

            if split_model or split_head:
                self.parameterset_description = dataclasses.replace(
                    self.parameterset_description,
                    parameter_split_indices=[1],
                )

                if split_model:
                    out_channels -= self.x_shape[0]
                    in_channels += self.x_shape[0]
                else:
                    out_channels = (self.x_shape[0], out_channels - self.x_shape[0])
                    model_kwargs["detach_subnetworks"] = (False, detach_split_model)

            base_net = get_model(in_channels, out_channels, **model_kwargs)
            max_scale_factor = base_net.max_scale_factor

            if self.split_model:
                if base_model is None:
                    pre_net = get_model(
                        pre_net_in_channels, pre_net_out_channels, **model_kwargs
                    )
                else:
                    pre_net = base_model.bayesian_net.net

                base_net = SplitModelWrapper(
                    net=base_net,
                    pre_net=pre_net,
                    detach_pre_net=detach_split_model,
                )

            bayesian_net = networks.BayesianSamplingWrapper(net=base_net)

        bayesian_net = torch.compile(bayesian_net) if compile_model else bayesian_net
        net = DistributionWrapper(
            net=bayesian_net,
            parameter_description=self.parameterset_description,
            naive_restore_func=self.naive_restore,
            project_func=self.project,
            pad_base_size=max_scale_factor,
            input_mean=self.data_module.input_mean,
            input_std=self.data_module.input_std,
        )

        ## Set network wrapper (optimizer, scheduler, ema & ddp)
        self.net = utils.NetWrapper(
            net,
            optimizer_type="adam",
            optimizer_params=dict(lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay),
            lr_step=lr_step,
            scheduler_type=scheduler_type,
            steps=steps,
            device=self.device,
            ddp_active=self.ddp.is_active,
        )

    def train(self) -> None:
        """Set model to training mode."""
        self.net.train()
        self.distortion_model.train()

    def eval(self) -> None:
        """Set model to evaluation mode."""
        self.net.eval()
        self.distortion_model.eval()

    @property
    def bayesian_net(self) -> networks.BayesianSamplingWrapper:
        """The Bayesian sampling wrapper around the base network."""
        return self.net.net.net

    @bayesian_net.setter
    def bayesian_net(self, net: networks.BayesianSamplingWrapper) -> None:
        """Set the Bayesian sampling wrapper."""
        self.net.net.net = net

    def kl_loss(self) -> torch.Tensor:
        """Compute KL divergence loss from variational layers.

        Returns:
            Scalar tensor with KL loss.
        """
        return self.bayesian_net.kl_loss()  # / len(self.data_module.train_set)

    def split_batch(
        self, batch: tuple[Any, ...], n_chunks: int
    ) -> list[tuple[Any, ...]]:
        """Split a batch into multiple chunks.

        Args:
            batch: Input batch tuple.
            n_chunks: Number of chunks to split into.

        Returns:
            List of batch chunks.
        """
        return datasets.split_batch(batch, n_chunks)

    def process_batch(
        self, batch: tuple[Any, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Process a batch: distort, extract target, and get mask.

        Args:
            batch: Input batch tuple.

        Returns:
            Tuple of (x_distorted, x_org, mask).
        """
        batch = utils.move_to_device(batch, self.device)
        x_org = self.target(batch)
        x_distorted = self.distort(batch)
        mask = self.mask(batch)
        return x_distorted, x_org, mask

    def distort(self, x: Any) -> torch.Tensor:
        """Apply distortion to input.

        Args:
            x: Input data.

        Returns:
            Distorted tensor.
        """
        x_distorted = self.distortion_model.distort(x)
        return x_distorted

    def target(self, x: Any) -> torch.Tensor:
        """Extract target/ground truth from input.

        Args:
            x: Input data.

        Returns:
            Target tensor.
        """
        return self.distortion_model.target(x)

    def mask(self, x: Any) -> torch.Tensor | None:
        """Extract mask from input if available.

        Args:
            x: Input data.

        Returns:
            Mask tensor or None.
        """
        if hasattr(self.distortion_model, "mask"):
            return self.distortion_model.mask(x)
        else:
            return None

    def restore(
        self, x_distorted: torch.Tensor, use_best: bool = True, **kwargs: Any
    ) -> tuple[torch.Tensor, ...]:
        """Restore image from distorted input.

        Args:
            x_distorted: Distorted input tensor.
            use_best: Whether to use best model checkpoint.
            **kwargs: Additional arguments passed to network.

        Returns:
            Tuple of distribution parameters.
        """
        parameters = self.net(x_distorted, use_best=use_best, **kwargs)
        return parameters

    ## Save and load
    ## -------------
    def state_dict(self) -> dict[str, Any]:
        """Get model state dictionary for saving.

        Returns:
            Dictionary containing model state.
        """
        state_dict = {}
        state_dict["input_args"] = self.input_args
        state_dict["net"] = self.net.state_dict()
        state_dict["extra_data"] = self.extra_data
        if self.ensemble_models is not None:
            state_dict["ensemble_models"] = [
                model.state_dict() for model in self.ensemble_models
            ]
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load model state from dictionary.

        Args:
            state_dict: State dictionary to load.
        """
        self.net.load_state_dict(state_dict["net"])
        self.extra_data = state_dict["extra_data"]

    @classmethod
    def load(
        cls, checkpoint_filename: str, device: str | torch.device = "cpu", **kwargs: Any
    ) -> Self:
        """Load model from checkpoint file.

        Args:
            checkpoint_filename: Path to checkpoint file.
            device: Device to load model on.
            **kwargs: Additional arguments to override saved config.

        Returns:
            Loaded model instance.
        """
        state_dict = torch.load(
            checkpoint_filename, map_location=device, weights_only=False
        )
        input_args = state_dict.pop("input_args")
        input_args.update(kwargs)

        model = cls(device=device, **input_args)
        model.load_state_dict(state_dict)
        return model

    @classmethod
    def load_ensemble(
        cls,
        checkpoint_filenames: Sequence[str],
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> Self:
        """Load ensemble of models from checkpoint files.

        Args:
            checkpoint_filenames: Sequence of checkpoint file paths.
            device: Device to load models on.
            **kwargs: Additional arguments to override saved config.

        Returns:
            Model with ensemble of loaded models.
        """
        ensemble_models = []
        for checkpoint_filename in checkpoint_filenames:
            ensemble_models.append(
                cls.load(checkpoint_filename, device=device, **kwargs)
            )

        input_arg_keys = ensemble_models[0].input_args.keys()
        input_args_sets = {
            key: {model.input_args[key] for model in ensemble_models}
            for key in input_arg_keys
        }

        input_args = {
            key: next(iter(values)) if len(values) == 1 else None
            for key, values in input_args_sets.items()
        }

        model = cls(device=device, ensemble_models=ensemble_models, **input_args)
        return model
