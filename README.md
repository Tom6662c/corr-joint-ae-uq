## It depends: Incorporating correlations for joint aleatoric and epistemic uncertainties of high-dimensional output spaces ##

This code was originally inspired by and reuses parts of the [Github Repository](https://github.com/EliasNehme/NPPC)

This repository contains examples for training the following datasets and distortions:

- MNIST + Inpainting
- CelebA HQ + Colorization
- CelebA HQ + Inpainting eyes
- Flying Chairs (Optical Flow)
- NYU Depth V2 (Depth Estimation)

The `source/` folder contains the main code, while `run_joint.py` contains the script for running the examples.

## Dataset Preparation

Dataset preparation scripts are located in the `scripts/` folder. Before training or evaluating models, you need to prepare the datasets.

### MNIST

MNIST will be automatically downloaded when you run the preparation script:

```bash
python scripts/convert_dataset_mnist.py
```

The dataset will be downloaded to `~/datasets` by default.

### CelebA HQ

The CelebA HQ dataset preparation script downloads data from Kaggle and processes it:

```bash
python scripts/convert_dataset_celeba.py
```

**Requirements:**

- Kaggle API credentials (set up using `kagglehub` or Kaggle API)
- The script downloads:
  - [CelebAMask-HQ](https://www.kaggle.com/ipythonx/celebamaskhq) dataset
  - [CelebA-HQ Resized 256x256](https://www.kaggle.com/badasstechie/celebahq-resized-256x256) dataset

The script creates train/valid/test splits and generates a zip file at `~/datasets/CelebAMask-HQ-256.zip`.

### Flying Chairs

The Flying Chairs dataset preparation script downloads and processes the dataset:

```bash
python scripts/convert_dataset_flying_chairs.py
```

The script:

- Downloads the dataset from the official source
- Resizes images and flow files
- Creates train/valid/test splits (80/10/10)
- Generates a zip file at `~/datasets/flying_chairs.zip`

### NYU Depth V2

The NYU Depth V2 preparation script converts the dataset into the format expected by the training pipeline:

```bash
python scripts/convert_dataset_nyu_depth_v2.py
```

The script writes the processed dataset to `~/datasets/nyu_depth_v2` by default.

**Note:** The default dataset directory is `~/datasets`. You can modify the `dataset_dir` variable in each script if you want to use a different location, or override it using the `dataset_path` parameter when running `run_joint.py`.

## Usage

The script uses [Hydra](https://hydra.cc/) for configuration management. Configuration files are located in the `configs/` directory.

### Basic Usage

Run the script with a dataset configuration:

```bash
python run_joint.py --config-name=mnist
python run_joint.py --config-name=celeba
python run_joint.py --config-name=flying
python run_joint.py --config-name=nyu
```

### Training

To train a model, set `training.train=true`:

```bash
python run_joint.py --config-name=mnist training.train=true
```

### Evaluation

To evaluate a trained model, set evaluation parameters:

```bash
# Full evaluation
python run_joint.py --config-name=mnist training.train=false evaluation.full_eval=true load=true load_path=/path/to/model

# Evaluate specific subsets
python run_joint.py --config-name=celeba training.train=false evaluation.subsets=[valid_subset,test] load=true load_path=/path/to/model
```

### Overriding Configuration Parameters

You can override any configuration parameter from the command line:

```bash
# Override training steps and batch size
python run_joint.py --config-name=mnist training.steps=30000 training.batch_size=128

# Override device
python run_joint.py --config-name=celeba device=cuda:1

# Override dataset path
python run_joint.py --config-name=flying dataset_path=~/my_datasets

# Override uncertainty distribution settings
python run_joint.py --config-name=mnist uncertainty.directions=16 uncertainty.distribution=lrd
```

### Common Configuration Parameters

- **System**: `device`, `dataset_path`, `results_path`
- **Training**: `training.train`, `training.steps`, `training.batch_size`, `training.log_every`
- **Evaluation**: `evaluation.full_eval`, `evaluation.subsets`, `evaluation.full_large_eval`
- **Uncertainty**: `uncertainty.distribution`, `uncertainty.directions`, `uncertainty.gram_schmidt`
- **Bayesian**: `bayesian.vi`, `bayesian.mcd`, `bayesian.ensemble`

For a complete list of available parameters, see `configs/config.yaml`.

## Datasets

- [CelebA data](https://www.kaggle.com/datasets/badasstechie/celebahq-resized-256x256)
- [CelebA Metadata](https://github.com/switchablenorms/CelebAMask-HQ)
- [Flying Chairs](https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html)
- [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)