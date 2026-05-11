# Source Module Overview

This directory contains the core implementation of the NPPC (Neural Probabilistic Prediction and Calibration) framework for probabilistic image restoration with uncertainty quantification.

## Directory Structure

```
source/
├── __init__.py              # Top-level exports
├── trainer.py               # JointTrainer - main training loop
├── datasets/                # Dataset loading and distortion models
├── models/                  # Model definitions (JointModel, wrappers)
├── networks/                # Neural network architectures
├── utils/                   # Utility functions
├── distribution_training/   # Distribution creation and training utilities
├── distribution_evaluation/ # Distribution evaluation and metrics
└── distribution_analysis/   # Distribution analysis tools
```

---

## Core Modules

### `trainer.py`
**Purpose**: Main training orchestrator for joint probabilistic models.

**Key Components**:
- `JointTrainer`: Handles the complete training loop including:
  - Training with distribution parameter prediction
  - Evaluation and benchmarking
  - Logging and visualization (HTML reports, Plotly charts)
  - Checkpoint management
  - Distributed training support (DDP)

**Usage**: Primary entry point for training models that predict both mean and covariance parameters.

---

## `datasets/` - Dataset Management

Dataset loading, preprocessing, and distortion models for image restoration tasks.

### `common.py`
**Purpose**: Base classes and utilities for dataset management.

**Key Components**:
- `DataModule`: Base class for organizing train/valid/test splits
- `DistortedDataModule`: Base for datasets with distortion operations
- `ReconstructionDataModule`: Base for reconstruction tasks
- `DatasetWrapper`, `PairsDataset`: Dataset wrappers and utilities
- `find_data_folder()`, `split_dataset_indices()`: Helper functions

### `images.py`
**Purpose**: Classic vision datasets (images, optical flow).

**Key Components**:
- `ImageFilesDataset`: Generic image file loader
- `FlowImageFilesDataset`: Optical flow dataset loader
- `MNISTDataModule`, `CelebAHQ256DataModule`: Standard vision datasets
- `NYUDepthDataModule`: Standard depth dataset
- `FlyingChairsDataModule`: Optical flow dataset

### `distortion.py`
**Purpose**: Image distortion models for restoration tasks.

**Key Components**:
- `DistortionBase`: Base class for all distortion models
- `Denoising`: Additive Gaussian noise (optional clipping)
- `Inpainting`: Masked regions filled with a constant; restores masked pixels
- `Colorization`: Grayscale observation of a color image
- `SuperResolution`: Lower resolution via average pooling; optional Gaussian noise after downsampling
- `DistortedDataset`: Wraps a `DataModule` whose samples are already `(distorted, target, mask?)` tuples; splits components and applies optional transforms—used when the task is defined by the dataset (e.g. optical flow), not by a synthetic mask or noise model
- `AugmentedDistortion`: Same role as `DistortedDataset`, plus Kornia augmentations on the GPU during training (`training` mode) via `process_batch`
- `gen_mask()`: Builds rectangular boolean masks for inpainting

---

## `models/` - Model Definitions

Model architectures and wrappers for probabilistic prediction.

### `joint.py`
**Purpose**: Main probabilistic model combining network backbone with distribution prediction.

**Key Components**:
- `JointModel`: Core model class that:
  - Combines neural network backbone with distribution head
  - Supports various uncertainty methods (VI, MCD, Flipout)
  - Handles different distribution types (LRD, diagonal, mean-only)
  - Supports ensemble and split models
  - Manages distortion models and data modules

### `factory.py`
**Purpose**: Factory function for creating network architectures.

**Key Components**:
- `get_model()`: Creates various network types (UNet, ResUNet, etc.)

### `wrappers.py`
**Purpose**: Model wrappers for distribution prediction and model splitting.

**Key Components**:
- `DistributionWrapper`: Wraps network to predict distribution parameters
- `SplitModelWrapper`: Wraps models for split-head architectures

---

## `networks/` - Neural Network Architectures

Network building blocks and architectures.

### `utils.py`
**Purpose**: Network utilities and building blocks.

**Key Components**:
- `Sequential`: Enhanced sequential container
- `SelectChannels`: Channel selection layer
- `SkipConnection`, `ShortcutBlock`: Skip connection utilities
- `ResBlock`: Residual block
- `Attention`: Attention mechanism
- `factor_weights()`: Weight factorization utilities
- Context managers for network operations

### `bayesian.py`
**Purpose**: Bayesian neural network components.

**Key Components**:
- `BayesianSamplingWrapper`: Wrapper for Bayesian sampling
- `MeanFieldGaussianConv2d`: Mean-field Gaussian convolution
- `MonteCarloDropout2d`: Monte Carlo dropout layer
- `set_dnn_to_bnn_flag()`: Flag setting for BNN conversion
- Custom initialization classes

### `cnn.py`
**Purpose**: CNN architectures for image processing.

**Key Components**:
- `UNet`: Standard U-Net architecture
- `UNetStandardized`: U-Net with standardization
- `ResUNet`: Residual U-Net
- `ResCNN`: Residual CNN (EDSR-style)

---

## `utils/` - Utility Functions

General-purpose utilities used throughout the codebase.

### `random.py`
**Purpose**: Random seed management.

**Key Components**:
- `set_random_seed()`: Set random seeds for reproducibility
- `EncapsulatedRandomState`: Context manager for isolated random state

### `profiling.py`
**Purpose**: Code profiling utilities.

**Key Components**:
- `run_and_profile()`: Context manager for line-by-line profiling
- `Timer`: Timing utility class

### `images.py`
**Purpose**: Image processing utilities.

**Key Components**:
- `sample_to_width()`: Resize images to target width
- `imgs_to_grid()`: Arrange images in a grid
- `img_to_png_str()`: Convert image to PNG string
- `make_name_list()`, `text_to_image_fitted()`: Text rendering utilities
- `make_vertical_title_img()`: Create vertical title images

### `tensors.py`
**Purpose**: Tensor manipulation utilities.

**Key Components**:
- `unpack()`, `rearrange()`, `rearrange_tree()`: Einops-style tensor operations
- `tree_flatten()`: Flatten nested structures
- `shaped_svd_rotation()`: SVD-based tensor rotation

### `models.py`
**Purpose**: Model-related utilities.

**Key Components**:
- `NetWrapper`: Wrapper for networks with optimizer, scheduler, EMA, DDP
- `get_last_layer()`, `replace_last_layer()`: Layer manipulation utilities

### `ddp.py`
**Purpose**: Distributed Data Parallel (DDP) management.

**Key Components**:
- `DDPManager`: Manages DDP setup and coordination

### `slurm.py`
**Purpose**: SLURM job scheduling utilities.

**Key Components**:
- Functions for querying SLURM job information

### `misc.py`
**Purpose**: Miscellaneous utilities.

**Key Components**:
- `StatusMessages`: Status message management
- `LoopLoader`: Iterable wrapper with progress tracking
- `InputMapping`: Input feature mapping utilities
- `move_to_device()`, `get_gpu_tensors()`: Device management

### `io.py`
**Purpose**: File I/O utilities for various formats.

**Key Components**:
- `read()`, `write()`: Generic file read/write with format detection
- `readPFM()`, `writePFM()`: PFM (Portable Float Map) format
- `readFlow()`, `writeFlow()`: Optical flow format
- `readImage()`, `writeImage()`: Image format support
- `readFloat()`, `writeFloat()`: Custom float format

---

## `distribution_training/` - Distribution Training

Utilities for creating and training probabilistic distributions.

### `masking.py`
**Purpose**: Masking utilities for handling missing/invalid data.

**Key Components**:
- `mask_tensor()`, `mask_tensor_list()`: Apply masks to tensors
- `masked_normal_log_prob_correction()`: Correct log-prob for masked data
- `masked_normal_entropy_correction()`: Correct entropy for masked data
- Mask correction dictionaries

### `postprocessing.py`
**Purpose**: Postprocessing functions for distribution parameters.

**Key Components**:
- `get_unit_vector()`, `get_projected_vector()`: Vector normalization
- `gram_schmidt()`: Gram-Schmidt orthogonalization
- `svd_rotation()`, `fall_back_svd_rotation()`: SVD-based rotation
- `set_min_std()`: Minimum standard deviation enforcement
- `epistemic_cov_factor()`, `aleatoric_cov_factor()`: Covariance factor extraction
- `expectation()`: Expectation computation
- Postprocessing and normalization dictionaries

### `distribution_creation.py`
**Purpose**: Functions for creating PyTorch distributions from parameters.

**Key Components**:
- `create_normal_diag_plus_lr()`: Normal with diagonal plus low-rank
- `create_mixture_normal_*()`: Mixture distribution variants
- `CreateDistributionFunction`: Factory class for distribution creation
- `get_data_flattening()`: Data shape flattening utilities
- `create_distribution_dict`: Dictionary of distribution creation functions

### `parameter_description.py`
**Purpose**: Description of distribution parameter structure.

**Key Components**:
- `DistributionParameter`: Description of a single parameter (packing, normalization, postprocessing)
- `ParametersetDescription`: Description of a set of parameters
- Parameter unpacking and denormalization utilities

### `distribution_description.py`
**Purpose**: Description of how to create distributions from parameters.

**Key Components**:
- `DistributionDescription`: Specifies distribution type, parameter handling, transformations
- `get_data_reduction()`, `get_cov_factor_flattening()`: Data shape utilities

### `distribution_factory.py`
**Purpose**: Factory for determining available distributions.

**Key Components**:
- `get_available_distributions()`: Returns available distribution types for a parameter set

### `loss_computation.py`
**Purpose**: Loss computation for distribution training.

**Key Components**:
- `get_nll_and_entropy()`: Compute negative log-likelihood and entropy
- `get_inner_dist_and_transform()`: Get inner distribution and transform
- `calc_projection_error()`: Compute projection error
- `loss_normalization()`: Loss normalization utilities

---

## `distribution_evaluation/` - Distribution Evaluation

Evaluation and analysis of predicted distributions.

### `error_metrics.py`
**Purpose**: Error metrics for predictions.

**Key Components**:
- `get_l1_l2()`: Compute L1 and L2 errors
- `base_metrics()`: Standard error metrics (MSE, MAE, etc.)

### `lrd_evaluation.py`
**Purpose**: Evaluation of Low-Rank plus Diagonal (LRD) distributions.

**Key Components**:
- `eval_lrd()`: Main evaluation function for LRD distributions
- `create_and_analyze_lrd_distribution_parameters()`: Create and analyze LRD parameters
- `ParametersRecipe`, `SvdRecipe`: Recipe dataclasses for parameter evaluation
- Supports both deterministic and sampled evaluation

### `diagonal_evaluation.py`
**Purpose**: Evaluation of diagonal-only distributions.

**Key Components**:
- `eval_d()`: Main evaluation function for diagonal distributions
- `DiagRecipe`: Recipe dataclass for diagonal evaluation

### `mean_evaluation.py`
**Purpose**: Evaluation of mean-only distributions.

**Key Components**:
- `eval_m()`: Main evaluation function for mean-only distributions

---

## `distribution_analysis/` - Distribution Analysis

Analysis tools for understanding distribution properties.

### `svd_analysis.py`
**Purpose**: SVD-based analysis of distributions.

**Key Components**:
- `svd_reduction_diag()`: SVD reduction for diagonal analysis
- `diag_var_analysis()`, `diag_std_analysis()`: Diagonal variance/std analysis
- `dict_append_to_key()`, `generate_key_dict()`: Dictionary utilities

### `eigenvalue_bounds.py`
**Purpose**: Eigenvalue bound computation.

**Key Components**:
- `get_eigenvalue_bounds()`: Compute eigenvalue bounds for distributions

---

## Import Patterns

### Top-Level Imports
```python
from source import utils, datasets, networks
from source.trainer import JointTrainer
from source.models import JointModel
```

### Module-Specific Imports
```python
from source.datasets import DataModule, Denoising, Inpainting
from source.networks import UNet, ResUNet
from source.distribution_training import (
    DistributionDescription,
    get_nll_and_entropy,
    create_normal_diag_plus_lr,
)
from source.distribution_evaluation import eval_lrd, eval_d, eval_m
```

---

## Key Concepts

### Distribution Types
- **LRD (Low-Rank plus Diagonal)**: Covariance = low-rank + diagonal
- **Diagonal**: Diagonal covariance only
- **Mean-only**: Deterministic prediction (no uncertainty)

### Uncertainty Methods
- **VI (Variational Inference)**: Bayesian neural networks with variational posterior
- **MCD (Monte Carlo Dropout)**: Dropout-based uncertainty
- **Flipout**: Efficient Bayesian layers

### Distortion Types
- **Denoising**: Additive Gaussian noise on the clean image
- **Inpainting**: Known mask; missing pixels replaced (e.g. with dataset mean)
- **Colorization**: Luminance-only observation; predict chroma
- **Super-resolution**: Downsampled observation; predict high resolution (see `SuperResolution` in `distortion.py`)
- **Distorted dataset** (`distorted_dataset`): Pairs come from the dataset loader; `DistortedDataset` only unpacks and optionally transforms them
- **Augmented distortion** (`augmented_distortion`): Like distorted dataset, with extra Kornia augmentations while training (NYU Depth V2 config uses this)
