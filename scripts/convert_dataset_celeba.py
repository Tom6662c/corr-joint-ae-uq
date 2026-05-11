# %%
import pandas as pd
from pathlib import Path
import shutil
import requests
import kagglehub

# %%


dataset_dir = Path("~/datasets").expanduser()
orig_dir = dataset_dir / "celeba_hq_256"
target_dir = dataset_dir / "CelebAMask-HQ-256"

# %%


# Download latest version of the Kaggle datasets
# CelebAMask-HQ: https://www.kaggle.com/ipythonx/celebamaskhq
# CelebA-HQ Resized: https://www.kaggle.com/badasstechie/celebahq-resized-256x256
path_celeba_mask_hq = kagglehub.dataset_download("ipythonx/celebamaskhq")
path_celeba_hq_resized = kagglehub.dataset_download(
    "badasstechie/celebahq-resized-256x256"
)

print("Path to CelebAMask-HQ dataset files:", path_celeba_mask_hq)
print("Path to CelebA-HQ Resized dataset files:", path_celeba_hq_resized)

# Unzip the downloaded files
shutil.unpack_archive(path_celeba_mask_hq, dataset_dir / "CelebAMask-HQ")
shutil.unpack_archive(path_celeba_hq_resized, dataset_dir / "celeba_hq_256")


# sources
# URLs for the datasets
url = "https://github.com/KaiserW/bald-recognition/raw/master/dataset/celeba/list_eval_partition.txt"

# Path to save the downloaded file
path = dataset_dir / "CelebAMask-HQ/list_eval_partition.txt"

# Download the file
response = requests.get(url, stream=True)
total_size = int(response.headers.get("content-length", 0))
with open(path, "wb") as file:
    file.write(response.content)


# %%

mapping = pd.read_fwf(
    dataset_dir / "CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt",
    widths=[11, 11, 11],
)

df = pd.read_csv(
    dataset_dir / "CelebAMask-HQ/list_eval_partition.txt",
    sep=" ",
    header=None,
    names=["image_id", "partition"],
)

joint_df = pd.merge(mapping, df, "left", left_on="orig_file", right_on="image_id")

df.partition.value_counts()

# %%
df.shape, len(list(orig_dir.glob("*")))
# %%
target_dir.mkdir(exist_ok=True, parents=True)

partition_names = ["train", "valid", "test"]

for partition_name in partition_names:
    (target_dir / partition_name).mkdir(exist_ok=True)

for file_index, partition in joint_df[["idx", "partition"]].itertuples(index=False):
    filename = f"{file_index:05}.jpg"
    print(filename)
    source = orig_dir / filename
    assert source.exists(), source
    destination = target_dir / partition_names[partition] / filename
    source.symlink_to(destination)

# %%
shutil.make_archive(str(target_dir), "zip", str(target_dir))
# %%
