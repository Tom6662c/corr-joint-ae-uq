from __future__ import annotations

from pathlib import Path
from operator import itemgetter
from typing import Any, Callable, Sequence

from PIL import Image
import numpy as np
import pandas as pd
import torch
import torch.utils
import torchvision
import h5py
from einops import rearrange, repeat
from torchvision.utils import flow_to_image

from ..utils import io as IO
from ..utils.images import apply_colormap, JET_LUT, BWR_LUT
from .common import (
    ReconstructionDataModule,
    DistortedDataModule,
    DatasetWrapper,
    PairsDataset,
    find_data_folder,
    split_dataset_indices,
)


class ImageFilesDataset(torch.utils.data.Dataset[torch.Tensor]):
    """Dataset loading RGB images from a folder or explicit filename list."""

    def __init__(
        self,
        filenames: Sequence[str | Path] | str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        meta_csv: str | Path | None = None,
    ) -> None:
        super().__init__()

        if isinstance(filenames, (str, Path)):
            filenames = list(sorted(Path(filenames).glob("*")))
        self.filenames = filenames
        if meta_csv is not None:
            df = pd.read_csv(meta_csv, index_col=0)
            names = [filename.name for filename in self.filenames]
            self.df = df.loc[names].reset_index(drop=True)
        else:
            self.df = None

        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Load a single image and apply optional transform."""
        filename = self.filenames[index]
        img = Image.open(filename).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


class FlowImageFilesDataset(
    torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]
):
    """Dataset pairing stacked images with corresponding optical flow tensors."""

    def __init__(
        self, path: str | Path, transform: Callable[[Any], torch.Tensor] | None = None
    ) -> None:
        self.path = Path(path)
        super().__init__()
        images = self.path.glob("*")
        sorted_images = sorted(images)
        self.filenames = [
            image.stem[:5] for image in sorted_images if image.suffix == ".flo"
        ]

        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return concatenated image pair and flow field for a sample id."""
        filename = self.filenames[index]
        ppm_img1 = Image.open(self.path / (filename + "_img1.ppm"))
        ppm_img2 = Image.open(self.path / (filename + "_img2.ppm"))
        img = np.concatenate((ppm_img1, ppm_img2), axis=2)
        flo_img = IO.read(self.path / (filename + "_flow.flo"))
        if self.transform is not None:
            img = self.transform(img)
            flo_img = self.transform(flo_img)
        return (img, flo_img)


class MNISTDataModule(ReconstructionDataModule):
    shape = (1, 28, 28)
    mean = 0.5
    std = 0.2

    def __init__(
        self,
        dataset_path: str | Path,
        n_valid: int = 256,
        rand_valid: bool = True,
        remove_labels: bool = False,
        store_dataset: bool = False,
        device: torch.device | str = "cpu",
        remove_digits: Sequence[int] | None = None,
    ):  # pylint: disable=abstract-method
        super().__init__()

        data_folder = find_data_folder(dataset_path, "MNIST")
        print(f"Loading data from: {data_folder}")

        ## Base dataset
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
            ]
        )
        train_set = train_set_orig = torchvision.datasets.MNIST(
            root=data_folder.parent, train=True, transform=transform
        )
        test_set = test_set_orig = torchvision.datasets.MNIST(
            root=data_folder.parent, train=False, transform=transform
        )

        ## Store dataset
        if store_dataset:
            train_set = DatasetWrapper(train_set, store_dataset=True)
            test_set = DatasetWrapper(test_set, store_dataset=True)

        train_digits = np.array(
            list(DatasetWrapper(train_set_orig, transform=itemgetter(1)))
        )
        test_digits = np.array(
            list(DatasetWrapper(test_set_orig, transform=itemgetter(1)))
        )

        ## Split
        if n_valid != 0:
            train_indices, valid_indices = split_dataset_indices(
                train_set, n_valid, rand=rand_valid
            )
            valid_set = train_set
            valid_digits = train_digits[valid_indices]
            train_digits = train_digits[train_indices]
            valid_full_set = torch.utils.data.Subset(valid_set, valid_indices)

        else:
            train_indices = np.arange(len(train_set))
            valid_indices = np.arange(len(test_set))
            valid_set = test_set
            valid_full_set = test_set
            valid_digits = test_digits

        if remove_digits is not None:
            train_keep = np.isin(train_digits, remove_digits, invert=True)
            valid_keep = np.isin(valid_digits, remove_digits, invert=True)
            train_indices = train_indices[train_keep]
            valid_indices = valid_indices[valid_keep]

        train_set = torch.utils.data.Subset(train_set, train_indices)
        valid_set = torch.utils.data.Subset(valid_set, valid_indices)

        self.train_set_info = train_set
        self.valid_set_info = valid_set
        self.valid_full_set_info = valid_full_set
        self.test_set_info = test_set

        ## Remove labels
        if remove_labels:
            train_set = DatasetWrapper(train_set, transform=itemgetter(0))
            valid_set = DatasetWrapper(valid_set, transform=itemgetter(0))
            valid_full_set = DatasetWrapper(valid_full_set, transform=itemgetter(0))
            test_set = DatasetWrapper(test_set, transform=itemgetter(0))

        ## set datasets
        self.train_set = train_set
        self.valid_set = valid_set
        self.valid_full_set = valid_full_set
        self.test_set = test_set


class CelebAHQ256DataModule(ReconstructionDataModule):
    mean = 0.5
    std = 0.5

    def __init__(
        self,
        img_size: int,
        dataset_path: str | Path,
        store_dataset: bool = False,
        query: str | None = None,
    ):
        super().__init__()

        self.img_size = img_size
        self.shape = (3, self.img_size, self.img_size)

        data_folder = find_data_folder(dataset_path, "CelebAMask-HQ-256")
        print(f"Loading data from: {data_folder}")

        ## Base dataset
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(
                    self.img_size,
                    interpolation=torchvision.transforms.InterpolationMode.BOX,
                ),
                torchvision.transforms.ToTensor(),
            ]
        )

        meta_csv = data_folder / "annotation.csv"
        ## Base dataset
        train_set = ImageFilesDataset(
            data_folder / "train", transform=transform, meta_csv=meta_csv
        )
        valid_full_set = valid_set = ImageFilesDataset(
            data_folder / "valid", transform=transform, meta_csv=meta_csv
        )
        test_set = ImageFilesDataset(
            data_folder / "test", transform=transform, meta_csv=meta_csv
        )

        if meta_csv:
            train_df = train_set.df
            valid_df = valid_full_df = valid_set.df
            test_df = test_set.df

        ## Store dataset
        if store_dataset:
            train_set = DatasetWrapper(train_set, store_dataset=True)
            valid_full_set = valid_set = DatasetWrapper(valid_set, store_dataset=True)
            test_set = DatasetWrapper(test_set, store_dataset=True)

        if meta_csv:

            if query is not None:
                train_df = train_df.query(query)
                train_indices = train_df.index.values
                train_df = train_df.reset_index(drop=True)
                valid_df = valid_df.query(query)
                valid_indices = valid_df.index.values
                valid_df = valid_df.reset_index(drop=True)
                train_set = torch.utils.data.Subset(train_set, train_indices)
                valid_set = torch.utils.data.Subset(valid_set, valid_indices)

            self.train_set_info = PairsDataset(train_set, torch.tensor(train_df.values))
            self.valid_set_info = PairsDataset(valid_set, torch.tensor(valid_df.values))
            self.valid_full_set_info = PairsDataset(
                valid_full_set, torch.tensor(valid_full_df.values)
            )
            self.test_set_info = PairsDataset(test_set, torch.tensor(test_df.values))

            self.meta_info = list(test_df.columns)

        ## set datasets
        self.train_set = train_set
        self.valid_set = valid_set
        self.valid_full_set = valid_full_set
        self.test_set = test_set


class FlyingChairsDataModule(DistortedDataModule):
    output_mean = 0
    output_std = 10
    input_mean = 0
    input_std = 1
    in_channels = 6
    out_channels = 2
    vmap = False

    def __init__(self, dataset_path: str | Path, store_dataset: bool = False) -> None:
        super().__init__()

        self.shape = (2, 192, 256)

        data_folder = find_data_folder(dataset_path, "FlyingChairs_release")
        print(f"Loading data from: {data_folder}")

        ## Base dataset
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
            ]
        )

        ## Base dataset
        train_set = FlowImageFilesDataset(data_folder / "train", transform=transform)
        valid_set = FlowImageFilesDataset(data_folder / "valid", transform=transform)
        test_set = FlowImageFilesDataset(data_folder / "test", transform=transform)

        ## Store dataset
        if store_dataset:
            train_set = DatasetWrapper(train_set, store_dataset=True)
            valid_set = DatasetWrapper(valid_set, store_dataset=True)
            test_set = DatasetWrapper(test_set, store_dataset=True)

        ## set datasets
        self.train_set = train_set
        self.valid_set = valid_set
        self.test_set = test_set

    def visualize_distorted(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        return rearrange((x), "b (c2 c) h w -> c2 b c h w", c2=2)

    def visualize_restored_normalized(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        return flow_to_image(x).unsqueeze(0) / 255

    def visualize_offset_centered(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        return self.visualize_restored_normalized(subset, x, mask)

    @property
    def name_visualization_distorted(self) -> list[str]:
        return ["T1", "T2"]

    @property
    def name_visualization_restored(self) -> list[str] | None:
        return None

    @property
    def uncertainty_is_vectorizable(self):
        return False


class NYUDepthDataModule(DistortedDataModule):
    """NYU Depth V2 (RGB -> depth) using converted HDF5 file."""

    # Targets are centered in approximately [-0.5, 0.5] after normalization.
    output_mean = 5
    output_std = 5
    input_mean = 0.5
    input_std = 0.5
    in_channels = 3
    out_channels = 1
    # uncertainty_is_vectorizable = True

    def __init__(
        self,
        dataset_path: str | Path,
    ) -> None:
        super().__init__()

        # h, w = 480, 640
        h, w = 240, 320
        self.shape = (1, h, w)
        subset = "small"

        data_folder = find_data_folder(dataset_path, "nyu_depth_v2")
        h5_file = data_folder / "converted.h5"
        print(f"Loading NYU Depth V2 from: {h5_file}")

        file = h5py.File(h5_file, "r")[subset]
        train_valid_group = file["train_valid"]

        train_size = 695
        indices = np.random.RandomState(42).permutation(
            len(train_valid_group["images"])
        )
        train_indices = np.sort(indices[:train_size])
        valid_indices = np.sort(indices[train_size:])

        test_group = file["test"]

        self.train_set = PairsDataset(
            train_valid_group["images"][train_indices],
            train_valid_group["depths"][train_indices],
        )
        self.train_subset = PairsDataset(
            train_valid_group["images"][train_indices[:16]],
            train_valid_group["depths"][train_indices[:16]],
        )
        self.valid_set = PairsDataset(
            train_valid_group["images"][valid_indices],
            train_valid_group["depths"][valid_indices],
        )
        self.valid_subset = PairsDataset(
            train_valid_group["images"][valid_indices[:16]],
            train_valid_group["depths"][valid_indices[:16]],
        )
        self.test_set = PairsDataset(test_group["images"][:], test_group["depths"][:])

    def visualize_mask(
        self, subset: str, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        return None if mask is None else repeat(mask, "b 1 h w -> 1 b 3 h w").float()

    def visualize_distorted(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        # x: (b, 3, h, w)
        return x.unsqueeze(0)

    def visualize_restored(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        return self.visualize_restored_normalized(subset, x / 10, mask)

    def visualize_restored_normalized(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:

        color_img = apply_colormap(x)

        return rearrange(color_img, "b 1 h w c ->1 b c h w")

    def visualize_uncertainty_normalized(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        return repeat(x, "b 1 h w -> 1 b 3 h w")

    def visualize_offset_centered(
        self, subset: str, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        color_img = apply_colormap(x, vmin=-1, vmax=1, lut=BWR_LUT)

        return rearrange(color_img, "b 1 h w c ->1 b c h w")

    @property
    def name_visualization_distorted(self) -> list[str]:
        return None

    @property
    def name_visualization_restored(self) -> list[str] | None:
        return None


__all__ = [
    "ImageFilesDataset",
    "FlowImageFilesDataset",
    "MNISTDataModule",
    "CelebAHQ256DataModule",
    "FlyingChairsDataModule",
    "NYUDepthDataModule",
]
