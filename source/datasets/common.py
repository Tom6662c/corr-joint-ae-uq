from __future__ import annotations

from abc import abstractmethod
from functools import cached_property
from itertools import chain, product
from more_itertools import batched
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
import random

from PIL import Image
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils
import torchvision
from torchvision.utils import flow_to_image
from einops import rearrange, repeat, parse_shape, unpack
from ..utils import io as IO
import nibabel as nib
from .. import utils
from .visualization_base import VisualizationBase


## Dataset utilsiary
## =================
def find_data_folder(
    data_folders: Sequence[str | Path] | str | Path, folder_name: str
) -> Path:
    """Return the first matching data folder containing `folder_name`."""
    if isinstance(data_folders, (str, Path)):
        data_folders = (Path(data_folders),)
    data_folder = None
    for data_folder_tmp in data_folders:
        data_folder_tmp = Path(data_folder_tmp) / folder_name
        if data_folder_tmp.is_dir():
            data_folder = data_folder_tmp
            break
    if data_folder is None:
        raise Exception(
            "Could not find the data in any of the provided folders "
            f"{', '.join(str(f) for f in data_folders)}"
        )
    return data_folder


def split_dataset_indices(
    dataset: Sequence[Any], split_size: int, rand: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Split dataset indices into two parts with optional deterministic shuffle."""
    n_samples = len(dataset)
    if rand:
        indices = np.random.RandomState(42).permutation(
            n_samples
        )  # pylint: disable=no-member
    else:
        indices = np.arange(n_samples)
    indices1 = indices[:-split_size]
    indices2 = indices[-split_size:]
    return indices1, indices2


def split_dataset(
    dataset: torch.utils.data.Dataset[Any],
    split_size: int,
    rand: bool = True,
    return_indices: bool = False,
) -> (
    tuple[torch.utils.data.Subset[Any], torch.utils.data.Subset[Any]]
    | tuple[
        torch.utils.data.Subset[Any],
        torch.utils.data.Subset[Any],
        np.ndarray,
        np.ndarray,
    ]
):
    """Split a dataset into two subsets; optionally return the index arrays."""
    indices1, indices2 = split_dataset_indices(dataset, split_size, rand=rand)
    dataset1 = torch.utils.data.Subset(dataset, indices1)
    dataset2 = torch.utils.data.Subset(dataset, indices2)

    if return_indices:
        return dataset1, dataset2, indices1, indices2
    else:
        return dataset1, dataset2


def split_batch(batch: Any, split_size: int | Sequence[int]) -> tuple[Any, ...]:
    """Recursively splits every tensor in the batch tree into n parts, returns a tuple of trees."""
    if split_size is None:
        return [batch]
    if isinstance(batch, (tuple, list)):
        # Recursively split each element and zip back together to maintain structure
        split_elems = [split_batch(b, split_size) for b in batch]
        return tuple(zip(*split_elems, strict=True))
    elif isinstance(batch, dict):
        # For dict, split each value and rebuild dicts
        split_items = {k: split_batch(v, split_size) for k, v in batch.items()}
        current_split_size = len(next(iter(split_items.values())))
        return tuple(
            {k: v_parts[i] for k, v_parts in split_items.items()}
            for i in range(current_split_size)
        )
    elif hasattr(batch, "shape"):
        # Assume it's a tensor-like object
        splits = torch.split(batch, split_size, dim=0)
        return splits
    else:
        raise NotImplementedError(f"Unsupported batch type: {type(batch)}")


class TupleStorage:
    """Fixed-size tuple-based storage for caching dataset samples."""

    def __init__(
        self, length: int, first_sample: tuple[Any, ...], device: torch.device | str
    ) -> None:
        self.storage_tuple = tuple(
            torch.zeros(
                (length,) + getattr(element, "shape", ()),
                dtype=getattr(element, "dtype", type(element)),
                device=device,
            )
            for element in first_sample
        )

    def __len__(self) -> int:
        return len(self.storage_tuple[0])

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        return tuple(element[index] for element in self.storage_tuple)

    def __setitem__(self, index: int, x: tuple[Any, ...]) -> None:
        assert len(x) == len(self.storage_tuple)
        for storage_element, element in zip(self.storage_tuple, x, strict=True):
            storage_element[index] = element


class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset: torch.utils.data.Dataset[Any],
        store_dataset: bool = False,
        fixed_size_tensor: bool = True,
        device: torch.device | str | None = None,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        super().__init__()

        self.dataset = dataset
        self.transform = transform

        if not store_dataset:
            self.stored = None
            self.is_stored = None
        elif fixed_size_tensor:
            x = self.dataset[0]
            if isinstance(x, tuple):
                self.stored = TupleStorage(len(self), x, device=device)
            else:
                self.stored = torch.zeros(
                    (len(self),) + x.shape, dtype=x.dtype, device=device
                )
            self.is_stored = torch.zeros((len(self),), dtype=torch.bool)
        else:
            self.stored = [None] * len(self)
            self.is_stored = torch.zeros((len(self),), dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        if self.stored is None:
            x = self.dataset[index]
        elif not self.is_stored[index]:
            x = self.dataset[index]
            self.stored[index] = x
            self.is_stored[index] = True
        else:
            x = self.stored[index]

        if self.transform is not None:
            x = self.transform(x)
        return x


class PairsDataset(torch.utils.data.Dataset):
    """Zip multiple datasets into tuples, optionally transforming the tuple."""

    def __init__(
        self,
        *datasets: torch.utils.data.Dataset[Any],
        transform: Callable[[tuple[Any, ...]], Any] | None = None,
    ) -> None:
        super().__init__()

        self.datasets = datasets
        self.transform = transform

    def __len__(self) -> int:
        return min([len(dataset) for dataset in self.datasets])

    def __getitem__(self, index: int) -> Any:
        x = tuple([dataset[index] for dataset in self.datasets])
        return x


def crop_scaled_pair(
    hr_img: Image.Image, lr_img: Image.Image, patch_size: int, method: str = "rand"
) -> tuple[Image.Image, Image.Image]:
    hr_width, _ = hr_img.size
    lr_width, lr_height = lr_img.size

    scale = hr_width // lr_width
    lr_patch_size = patch_size // scale
    if method.lower() == "rand":
        left = random.randrange(0, lr_width - lr_patch_size + 1)
        top = random.randrange(0, lr_height - lr_patch_size + 1)
    elif method.lower() == "center":
        left = (lr_width - lr_patch_size) // 2
        top = (lr_height - lr_patch_size) // 2
    else:
        raise Exception(f'Unsupported method type: "{method}"')
    right = left + lr_patch_size
    bottom = top + lr_patch_size

    lr_patch = lr_img.crop((left, top, right, bottom))

    left *= scale
    top *= scale
    right *= scale
    bottom *= scale
    hr_patch = hr_img.crop((left, top, right, bottom))

    return hr_patch, lr_patch


class CropScaledPair(nn.Module):
    """Module wrapper for `crop_scaled_pair` to use in torchvision pipelines."""

    def __init__(self, patch_size: int | None = None, method: str = "rand") -> None:
        super().__init__()
        self.patch_size = patch_size
        self.method = method

    def forward(
        self, imgs: tuple[Image.Image, Image.Image]
    ) -> tuple[Image.Image, Image.Image]:
        imgs = crop_scaled_pair(
            imgs[0], imgs[1], patch_size=self.patch_size, method=self.method
        )
        return imgs

    def __repr__(self) -> str:
        return (
            self.__class__.__name__
            + f"(patch={self.patch_size}, method={self.method.lower()})"
        )


## Datasets
## ========
class DataModule(object):
    """Base class for organizing train/valid/test datasets and evaluation hooks."""

    def get_dataloader(
        self,
        dataset,
        batch_size,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
        persistent_workers=False,
        **sampler_kwargs,
    ):
        batch_sampler_fn = getattr(self, "batch_sampler", None)
        if batch_sampler_fn is not None:
            batch_sampler = batch_sampler_fn(
                dataset=dataset, batch_size=batch_size, **sampler_kwargs
            )
        else:
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset, **sampler_kwargs
            )
            batch_sampler = torch.utils.data.BatchSampler(
                sampler, batch_size, drop_last=drop_last
            )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            batch_sampler=batch_sampler,
            pin_memory=pin_memory,
        )
        return dataloader

    def get_eval_batches(
        self, batch_size: int, eval_batch_size: int
    ) -> tuple[Any, dict[str, Any]]:
        dataloader = self.get_dataloader(
            dataset=getattr(self, "train_set", getattr(self, "train_full_set", None)),
            batch_size=batch_size,
            shuffle=True,
            seed=0,
            num_replicas=1,
            rank=0,
        )

        fixed_batch = next(iter(dataloader))

        eval_batches = {}

        for subset_name in ["train", "valid"]:
            subset = getattr(self, f"{subset_name}_subset", None)
            if subset is None:
                subset = getattr(
                    self,
                    f"{subset_name}_set",
                    getattr(self, f"{subset_name}_full_set", None),
                )
                current_batch_size = eval_batch_size
            else:
                current_batch_size = len(subset)

            dataloader = self.get_dataloader(
                dataset=subset,
                batch_size=current_batch_size,
                shuffle=True,
                seed=0,
                num_replicas=1,
                rank=0,
            )
            eval_batches[f"{subset_name}_subset"] = [next(iter(dataloader))]

        return fixed_batch, eval_batches

    def get_subset(
        self, subset: str, info: bool = False, raise_on_invalid: bool = True
    ):
        dataset = None
        info_name = "_info" if info else ""
        assert not info, "Info is not supported."
        if subset == "train_set":
            dataset = getattr(
                self,
                "train_set" + info_name,
                getattr(self, "train_full_set" + info_name, None),
            )
        elif subset == "train_full":
            dataset = getattr(
                self,
                "train_full_set" + info_name,
                getattr(self, "train_set" + info_name, None),
            )
        elif subset == "valid_set":
            dataset = getattr(
                self,
                "valid_set" + info_name,
                getattr(self, "valid_subset" + info_name, None),
            )
        elif subset == "valid_full":
            dataset = getattr(
                self,
                "valid_full_set" + info_name,
                getattr(self, "valid_set" + info_name, None),
            )
        elif subset == "valid_subset":
            dataset = getattr(
                self,
                "valid_subset" + info_name,
                getattr(self, "valid_set" + info_name, None),
            )
        elif subset == "train_subset":
            dataset = getattr(
                self,
                "train_subset" + info_name,
                getattr(self, "train_set" + info_name, None),
            )
        elif subset == "test":
            dataset = getattr(self, "test_set" + info_name, None)
        elif raise_on_invalid:
            raise ValueError(f"Invalid subset: {subset}")
        return dataset

    def eval_metrics(
        self, prediction: Any, ground_truth: Any, mask: Any, subset: str
    ) -> dict[str, Any]:
        """
        Evaluate the prediction against the ground truth.
        This method should be implemented in subclasses to provide specific evaluation metrics.
        """
        return {}

    @property
    def metric_keys(self) -> tuple[str, ...]:
        """
        Return the keys for the evaluation metrics.
        This method should be implemented in subclasses to provide specific evaluation keys.
        """
        return ()


class ReconstructionDataModule(DataModule):
    @property
    def output_mean(self) -> float:
        return self.mean

    @property
    def output_std(self) -> float:
        return self.std

    @property
    def input_mean(self) -> float:
        return self.mean

    @property
    def input_std(self) -> float:
        return self.std


class DistortedDataModule(DataModule, VisualizationBase):
    @property
    def uncertainty_is_vectorizable(self) -> bool:
        return False

    def is_subset_visualizable(self, subset: str) -> bool:
        return True


__all__ = [
    "find_data_folder",
    "split_dataset_indices",
    "split_dataset",
    "split_batch",
    "TupleStorage",
    "DatasetWrapper",
    "PairsDataset",
    "crop_scaled_pair",
    "CropScaledPair",
    "DataModule",
    "ReconstructionDataModule",
    "DistortedDataModule",
]
