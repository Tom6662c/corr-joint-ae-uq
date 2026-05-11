# %%
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
import source.IO as IO
from einops import reduce
import shutil
import requests
from zipfile import ZipFile
from tqdm.auto import tqdm

# %%
dataset_dir = Path("~/datasets").expanduser()
base_folder = dataset_dir / "FlyingChairs_release"
source_folder_dir = base_folder / "data"
target_folder_dir = base_folder / "resized"

# %%
# https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html#flyingchairs

url = "https://lmb.informatik.uni-freiburg.de/data/FlyingChairs/FlyingChairs.zip"
local_zip_path = base_folder / "FlyingChairs.zip"

# Download the zip file in chunks with progress bar
with requests.get(url, stream=True) as r:
    r.raise_for_status()
    total_size = int(r.headers.get("content-length", 0))
    with open(local_zip_path, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc=local_zip_path.name
    ) as pbar:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

# Unzip the file
with ZipFile(local_zip_path, "r") as zip_ref:
    zip_ref.extractall(base_folder)

# %%
for image in source_folder_dir.iterdir():
    if image.suffix == ".flo":
        print(image)
        filename = image.name[:5]

        # flo
        flo_img = IO.read(str(image))
        # os.path.join(source_folder_dir, image))
        resized_flo = reduce(
            np.array(flo_img), "(h h2) (w w2) c -> h w c", "mean", h2=2, w2=2
        )
        IO.write(str(target_folder_dir / image.name), resized_flo)

        # ppm
        ppm_source = image.with_suffix(".ppm")
        ppm_img1 = Image.open(str(ppm_source))
        resized_ppm1 = reduce(
            np.array(ppm_img1) / 255, "(h h2) (w w2) c -> h w c", "mean", h2=2, w2=2
        )
        resized_ppm1 = Image.fromarray((resized_ppm1 * 255).astype(np.uint8))
        resized_ppm1.save(str(target_folder_dir / ppm_source.name), "PPM")

        ppm2_source = image.parent / (filename + "_img2.ppm")
        ppm_img2 = Image.open(str(ppm2_source))
        resized_ppm2 = reduce(
            np.array(ppm_img2) / 255, "(h h2) (w w2) c -> h w c", "mean", h2=2, w2=2
        )
        resized_ppm2 = Image.fromarray((resized_ppm2 * 255).astype(np.uint8))
        resized_ppm2.save(str(target_folder_dir / ppm2_source.name), "PPM")


# %%


source_dir = base_folder / "resized"
# source_train_val_txt = base_folder / "FlyingChairs_train_val.txt"

# df = pd.DataFrame(columns=["filename"])

# with open(source_train_val_txt) as f:
#     content = f.read().splitlines()

# df["dataset"] = content

sorted_images = sorted(source_dir.iterdir())


df = pd.DataFrame(
    [int(image.name[:5]) for image in sorted_images if image.suffix == ".flo"],
    columns=["filename"],
)


X = df["filename"].values
X_train, X_valtest = train_test_split(X, test_size=0.20, random_state=42)
X_val, X_test = train_test_split(X_valtest, test_size=0.50, random_state=42)

for x_train_value in X_train:
    df.loc[df["filename"] == x_train_value, "dataset"] = "train"

for x_val_value in X_val:
    df.loc[df["filename"] == x_val_value, "dataset"] = "valid"

for x_test_value in X_test:
    df.loc[df["filename"] == x_test_value, "dataset"] = "test"

df.to_csv(base_folder / "flying_chairs_train_val.csv", index=False)
df["dataset"].value_counts()

# %%
df = pd.read_csv(base_folder / "flying_chairs_train_val.csv")
df.head()
# %%
source_dir = base_folder / "resized"
destination_train_dir = base_folder / "train"
destination_valid_dir = base_folder / "valid"
destination_test_dir = base_folder / "test"
# %%
sorted_images = sorted(source_dir.iterdir())
for image in sorted_images:
    if image.suffix == ".flo":
        print(image)
        filename = int(image.name[:5])

        if df.loc[df["filename"] == filename]["dataset"].values == "train":
            destination_dir = destination_train_dir
        elif df.loc[df["filename"] == filename]["dataset"].values == "valid":
            destination_dir = destination_valid_dir
        elif df.loc[df["filename"] == filename]["dataset"].values == "test":
            destination_dir = destination_test_dir
        else:
            raise ValueError(f"Invalid dataset: {df.loc[df['filename']]}")

        source_flo_file = source_dir / f"{filename:05}_flow.flo"
        source_ppm1_file = source_dir / f"{filename:05}_img1.ppm"
        source_ppm2_file = source_dir / f"{filename:05}_img2.ppm"

        destination_flo_file = destination_dir / f"{filename:05}_flow.flo"
        destination_ppm1_file = destination_dir / f"{filename:05}_img1.ppm"
        destination_ppm2_file = destination_dir / f"{filename:05}_img2.ppm"

        source_flo_file.symlink_to(destination_flo_file)
        source_ppm1_file.symlink_to(destination_ppm1_file)
        source_ppm2_file.symlink_to(destination_ppm2_file)

# %%

# Create a temporary directory to hold the folders to be zipped
temp_dir = base_folder / "temp_zip"
temp_dir.mkdir(exist_ok=True)

# Copy the directories to the temporary directory
shutil.copytree(destination_train_dir, temp_dir / "train")
shutil.copytree(destination_valid_dir, temp_dir / "valid")
shutil.copytree(destination_test_dir, temp_dir / "test")

# Create the zip file
shutil.make_archive(str(dataset_dir / "flying_chairs"), "zip", str(temp_dir))

# Clean up the temporary directory
shutil.rmtree(temp_dir)

# %%
