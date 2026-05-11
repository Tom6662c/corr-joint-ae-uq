# %%
from pathlib import Path
import numpy as np
import requests
from tqdm.auto import tqdm
import h5py
import pandas as pd
from einops import rearrange, reduce

# %%
dataset_dir = Path("~/datasets").expanduser()
base_folder = dataset_dir / "nyu_depth_v2"
base_folder.mkdir(exist_ok=True)
local_mat_path = base_folder / "nyu_depth_v2_labeled.h5"
train_list_path = base_folder / "train_list.txt"
test_list_path = base_folder / "test_list.txt"
converted_file_path = base_folder / "converted.h5"

train_size = 695

# %%

url = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
train_list_url = "https://raw.githubusercontent.com/davidstutz/nyu-depth-v2-tools/refs/heads/master/list_train.txt"
test_list_url = "https://raw.githubusercontent.com/davidstutz/nyu-depth-v2-tools/refs/heads/master/list_test.txt"
# %%

# Download the labeled dataset in chunks with progress bar
with requests.get(url, stream=True) as r:
    r.raise_for_status()
    total_size = int(r.headers.get("content-length", 0))
    with open(local_mat_path, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc=local_mat_path.name
    ) as pbar:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))


# %%

# save splits to file
with open(train_list_path, "w") as f:
    f.write(requests.get(train_list_url).text)
with open(test_list_path, "w") as f:
    f.write(requests.get(test_list_url).text)

# %%
data = h5py.File(local_mat_path, "r")


train_list = pd.read_csv(train_list_path, header=None).values.flatten() - 1
test_list = pd.read_csv(test_list_path, header=None).values.flatten() - 1

train_valid_images = (data["images"][train_list] / 255.0).astype(np.float32)
train_valid_depths = data["depths"][train_list]
test_images = (data["images"][test_list] / 255.0).astype(np.float32)
test_depths = data["depths"][test_list]

train_valid_images.shape, test_images.shape, train_valid_depths.shape, test_depths.shape
# %%
train_valid_images_large = rearrange(train_valid_images, "b c w h -> b c h w")
train_valid_depths_large = rearrange(train_valid_depths, "b w h -> b 1 h w")
test_images_large = rearrange(test_images, "b c w h -> b c h w")
test_depths_large = rearrange(test_depths, "b w h -> b 1 h w")


train_valid_images_large.shape, test_images_large.shape, train_valid_depths_large.shape, test_depths_large.shape

train_valid_images_small = reduce(
    train_valid_images_large, "b c (h 2) (w 2) -> b c h w", "mean"
)
train_valid_depths_small = reduce(
    train_valid_depths_large, "b c (h 2) (w 2) -> b c h w", "mean"
)
test_images_small = reduce(test_images_large, "b c (h 2) (w 2) -> b c h w", "mean")
test_depths_small = reduce(test_depths_large, "b c (h 2) (w 2) -> b c h w", "mean")

image_chunk_shape_large = (1, *train_valid_images_large.shape[1:])
depth_chunk_shape_large = (1, *train_valid_depths_large.shape[1:])
image_chunk_shape_small = (1, *train_valid_images_small.shape[1:])
depth_chunk_shape_small = (1, *train_valid_depths_small.shape[1:])

# %%
with h5py.File(converted_file_path, "w") as converted_file:

    small_group = converted_file.create_group("small")

    train_group = small_group.create_group("train_valid")
    train_group.create_dataset(
        "images", data=train_valid_images_small, chunks=image_chunk_shape_small
    )
    train_group.create_dataset(
        "depths", data=train_valid_depths_small, chunks=depth_chunk_shape_small
    )

    test_group = small_group.create_group("test")
    test_group.create_dataset(
        "images", data=test_images_small, chunks=image_chunk_shape_small
    )
    test_group.create_dataset(
        "depths", data=test_depths_small, chunks=depth_chunk_shape_small
    )
# %%
