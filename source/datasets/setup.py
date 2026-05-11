"""Create data modules and distortion models without instantiating JointModel."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from . import images
from . import distortion
from . import augmentation
from .distortion import DistortionBase
from .common import DataModule


@dataclasses.dataclass
class DatasetDistortionSetup:
    """Result of create_dataset_and_distortion."""

    data_module: DataModule
    distortion_model: DistortionBase
    x_shape: tuple[int, ...]
    mask: torch.Tensor | None
    fourier_mapping_size: int | None


def create_dataset_and_distortion(
    *,
    dataset: str,
    data_folder: str,
    distortion_type: str,
    img_size: int | None = None,
    store_dataset: bool = False,
    ood: bool = False,
    device: str | torch.device = "cpu",
    fourier_mapping_size: int | None = None,
) -> DatasetDistortionSetup:
    """Create data module and distortion model without instantiating JointModel.

    Returns:
        DatasetDistortionSetup with data_module, distortion_model, x_shape,
        mask and fourier_mapping_size.
    """
    fourier_mapping_size_out = None

    if dataset == "mnist":
        data_module = images.MNISTDataModule(
            dataset_path=data_folder,
            remove_labels=True,
            store_dataset=store_dataset,
            n_valid=10_000,
            device=device,
            remove_digits=2 if ood else None,
        )

    elif dataset == "celeba_hq_256":
        data_module = images.CelebAHQ256DataModule(
            img_size=img_size,
            dataset_path=data_folder,
            store_dataset=store_dataset,
            query="~Wearing_Hat" if ood else None,
        )

    elif dataset == "flying_chairs":
        assert not ood
        data_module = images.FlyingChairsDataModule(
            dataset_path=data_folder,
            store_dataset=store_dataset,
        )

    elif dataset == "nyu_depth_v2":
        assert not ood
        data_module = images.NYUDepthDataModule(
            dataset_path=data_folder,
        )

    elif dataset == "celeba_srflow":
        assert not ood
        CelebASRFlowDataModule = getattr(images, "CelebASRFlowDataModule", None)
        if CelebASRFlowDataModule is None:
            raise ImportError(
                "CelebASRFlowDataModule not found in source.datasets.images. "
                "Ensure it is defined for the celeba_srflow dataset."
            )
        data_module = CelebASRFlowDataModule(
            dataset_path=data_folder, scale=8, store_dataset=store_dataset
        )

    else:
        raise Exception(f'Unsupported dataset: "{dataset}"')

    x_shape = data_module.shape
    mask = None

    if distortion_type == "denoising_1":
        distortion_model = distortion.Denoising(noise_std=1.0, clip_noise=True)

    elif distortion_type == "inpainting_1":
        mask = distortion.gen_mask(x_shape, 0, x_shape[-2] - 9, 0, x_shape[-1]).to(
            device
        )
        distortion_model = distortion.Inpainting(
            mask=mask, fill=data_module.output_mean
        ).to(device)

    elif distortion_type == "inpainting_2":
        mask = distortion.gen_mask(x_shape, 80, 149, 40, 214).to(device)
        distortion_model = distortion.Inpainting(
            mask=mask, fill=data_module.output_mean
        ).to(device)

    elif distortion_type == "colorization_1":
        distortion_model = distortion.Colorization().to(device)

    elif distortion_type == "super_resolution_1":
        distortion_model = distortion.SuperResolution(factor=2**1)

    elif distortion_type == "super_resolution_2":
        distortion_model = distortion.SuperResolution(factor=2**2)

    elif distortion_type == "super_resolution_3":
        distortion_model = distortion.SuperResolution(factor=2**3)

    elif distortion_type == "distorted_dataset":
        distortion_model = distortion.DistortedDataset(dataset=data_module)

    elif distortion_type == "augmented_distortion":
        distortion_model = augmentation.AugmentedDistortion(dataset=data_module)

    else:
        raise Exception(f'Unsupported distortion_type: "{distortion_type}"')

    return DatasetDistortionSetup(
        data_module=data_module,
        distortion_model=distortion_model,
        x_shape=x_shape,
        mask=mask,
        fourier_mapping_size=fourier_mapping_size_out,
    )
