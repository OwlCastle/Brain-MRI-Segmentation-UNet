# Brain MRI Segmentation with U-Net

## Overview

This project investigates U-Net architectures for brain lesion segmentation using magnetic resonance imaging (MRI).

Seven experimental configurations are evaluated to compare downsampling methods, upsampling methods, loss functions, and model capacity.

The best-performing configuration achieves a mean validation Dice Similarity Coefficient (DSC) of 91.64%. A lightweight U-Net achieves 91.08% while reducing the number of trainable parameters by approximately 75%.

## Dataset

The project uses the publicly available Brain MRI Segmentation dataset, containing MRI images and corresponding binary lesion masks from 110 patients.

- Patients: 110
- Unique MRI slices: 3,929
- Image dimensions: 256 × 256 × 3
- Training patients: 100
- Validation patients: 10
- Task: Binary semantic segmentation

The dataset is split at the patient level to prevent slices from the same patient appearing in both training and validation sets.

Images are normalized to the range [0, 1], and segmentation masks are converted into binary labels.

Dataset source:

- [Brain MRI Segmentation on Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)

The notebook supports automatic dataset downloading through `kagglehub` and manual loading from a local dataset archive.

## Model Architecture

The baseline model follows a U-Net encoder-decoder architecture with skip connections.

- Four encoder and decoder stages
- Initial feature channels: 32
- Batch normalization
- ReLU activation
- Max pooling for downsampling
- Transposed convolution for upsampling
- Sigmoid output for binary segmentation
- Total trainable parameters: 7,763,041

A lightweight variant reduces the initial feature channels from 32 to 16 while preserving the overall network structure.

## Implementation

- Modular U-Net architecture
- Configurable downsampling and upsampling layers
- Dice Loss and combined Dice-BCE Loss
- Patient-level dataset splitting
- Lesion-aware training sample selection
- Random affine data augmentation
- Automatic mixed-precision training
- Gradient accumulation
- Checkpoint saving and training resumption
- Patient-level volumetric segmentation evaluation
- Largest connected component post-processing
- Segmentation visualization and metric analysis

## Experimental Setup

All seven configurations use the same patient split, training budget, optimizer, augmentation strategy, and evaluation procedure.

| Parameter | Value |
|---|---|
| Epochs | 30 per configuration |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Micro-batch size | 4 |
| Gradient accumulation steps | 4 |
| Effective batch size | 16 |
| Random seed | 42 |
| Training precision | Mixed Precision (FP16) |
| Hardware | NVIDIA GeForce RTX 4090 |
| Platform | RunPod |
| Python | 3.12.3 |
| PyTorch | 2.8.0 + CUDA 12.8 |

Training augmentation includes reflection, rotation, scaling, and translation.

Bilinear interpolation is used for MRI images, while nearest-neighbor interpolation is used for segmentation masks.

## Evaluation Metrics

### Dice Similarity Coefficient

The Dice Similarity Coefficient measures the spatial overlap between predicted and ground-truth segmentation regions.

$$
DSC = \frac{2|P \cap G|}{|P| + |G|}
$$

where P represents the predicted lesion region and G represents the ground-truth lesion region.

Predicted slices are reconstructed into patient-level volumes, followed by largest connected component post-processing.

The final validation DSC is calculated as the arithmetic mean across all 10 validation patients.

### Dice Loss

A consistent soft Dice Loss is used for validation across all experimental configurations.

Unlike the volumetric DSC, validation Dice Loss is calculated at the slice level and subsequently averaged within and across patients.

## Experimental Results

| Configuration | Parameters | Best Validation DSC | Best Epoch | Final Validation DSC |
|---|---:|---:|---:|---:|
| Baseline U-Net | 7,763,041 | 91.47% | 30 | 91.47% |
| Strided Convolution | 8,546,401 | 90.42% | 19 | 81.54% |
| PixelUnshuffle | 8,111,201 | 91.03% | 28 | 81.59% |
| Bilinear Upsampling | 7,240,801 | 90.97% | 30 | 90.97% |
| PixelShuffle | 7,764,481 | 91.36% | 23 | 90.95% |
| Dice + BCE | 7,763,041 | **91.64%** | 22 | 91.15% |
| Lightweight U-Net | 1,942,577 | 91.08% | 23 | 90.86% |

Best checkpoints are selected according to mean validation DSC.

These results represent validation performance rather than independent test performance.

### Downsampling Methods

Three downsampling methods are evaluated:

- Max pooling
- Strided convolution
- PixelUnshuffle followed by channel projection

| Method | Best Validation DSC |
|---|---:|
| Max Pooling | 91.47% |
| Strided Convolution | 90.42% |
| PixelUnshuffle | 91.03% |

Learnable downsampling methods increase the number of parameters but do not demonstrate a clear improvement over max pooling in this experiment.

### Upsampling Methods

Three upsampling methods are evaluated:

- Transposed convolution
- Bilinear interpolation followed by channel projection
- PixelShuffle with learnable channel expansion

| Method | Best Validation DSC |
|---|---:|
| Transposed Convolution | 91.47% |
| Bilinear Interpolation | 90.97% |
| PixelShuffle | 91.36% |

All three methods achieve similar best validation scores. Bilinear upsampling reduces the parameter count by approximately 6.72%.

### Hybrid Loss Function

The baseline Dice Loss is compared with a combined Dice and Binary Cross-Entropy objective:

$$
L = 0.5L_{Dice} + 0.5L_{BCE}
$$

The combined objective achieves a best validation DSC of 91.64%, compared with 91.47% for the baseline.

The improvement is modest and does not establish consistent superiority over Dice Loss alone.

### Lightweight U-Net

| Metric | Baseline | Lightweight |
|---|---:|---:|
| Initial Channels | 32 | 16 |
| Trainable Parameters | 7,763,041 | 1,942,577 |
| Best Validation DSC | 91.47% | 91.08% |
| Final Validation DSC | 91.47% | 90.86% |
| Training and Validation Time | 36.4 min | 35.4 min |

The lightweight architecture reduces the parameter count by 74.98%, with a decrease of only 0.39 percentage points in best validation DSC.

The reduction in parameter count does not translate into a proportional reduction in runtime, as data augmentation, evaluation, and other computational overhead remain.

## Patient-Level Analysis

Patient-level evaluation reveals substantial variation that is not captured by aggregate segmentation metrics alone.

One validation case exhibits abrupt changes between zero and high DSC values across training epochs, despite a relatively smooth decrease in soft Dice Loss.

A possible explanation is the largest connected component post-processing step, which may remove the true lesion region when a larger false-positive region is present.

This hypothesis requires further verification using complete predicted volumes.

The observation highlights the importance of:

- Patient-level performance analysis
- Evaluating soft probability maps and binary segmentation masks
- Examining the sensitivity of segmentation metrics to post-processing
- Investigating difficult cases rather than relying exclusively on aggregate scores

## Visualization

The notebook generates:

- Training and validation loss curves
- Mean validation DSC curves
- Patient-specific performance curves
- Patient-level metric heatmaps
- Downsampling and upsampling comparisons
- Parameter count versus segmentation performance plots
- MRI segmentation examples
- Ground-truth and predicted boundary overlays

Segmentation examples are selected using the same validation slices across all configurations rather than selecting slices based on prediction quality.

## Repository Structure

```text
Brain-MRI-Segmentation-UNet/
├── brain_mri_segmentation.ipynb
└── README.md
```

The notebook contains the complete workflow, including embedded reference modules, dataset preparation, model definitions, training, evaluation, visualization, and result exporting.

## Requirements

- Python 3
- PyTorch
- CUDA-compatible GPU
- NumPy
- SciPy
- scikit-image
- Matplotlib
- pandas
- tqdm
- kagglehub
- Jupyter Notebook

Install the additional dependencies:

```bash
pip install numpy scipy scikit-image matplotlib pandas tqdm kagglehub notebook
```

A CUDA-enabled PyTorch installation is required.

## Usage

1. Open `brain_mri_segmentation.ipynb` in a GPU-enabled Jupyter environment.
2. Ensure that CUDA-enabled PyTorch is available.
3. Configure the working directory if necessary. The default path is `/workspace/hw4`.
4. Run the dataset preparation cells to download the dataset automatically.
5. Configure `EPOCHS` and `SELECTED` to specify the training duration and experimental configurations.
6. Execute the training, evaluation, and visualization cells.

The original experiments were conducted on RunPod.

For local execution, modify the workspace paths, including the paths used by the embedded reference-file cells, according to your environment.

## Generated Outputs

The notebook automatically generates:

- Best model checkpoints
- Training histories
- Patient-level Dice Loss and DSC records
- Experiment summary tables
- Dataset split information
- Segmentation visualizations
- Environment configuration
- A compressed results archive

Model checkpoints and datasets are not included in this repository.

## Limitations

- The experiments use a single random seed and a fixed patient-level split.
- The validation set contains only 10 patients.
- The same validation set is used for checkpoint selection and performance reporting.
- No independent test set or repeated-run statistical analysis is included.
- Small differences in DSC should not be interpreted as statistically established improvements.
- The original dataset directory contained two identical copies of the MRI slices, resulting in 7,858 loaded slice entries instead of 3,929 unique slices. This increased the number of optimization steps per epoch without introducing patient-level overlap between training and validation sets.
- Gradient accumulation does not exactly reproduce the behavior of a physical batch of 16, particularly for batch normalization and batch-level Dice Loss.
- The influence of largest connected component post-processing requires further investigation.

This project is intended for educational and experimental purposes, not clinical deployment.

## Technologies

Python · PyTorch · CUDA · U-Net · Medical Imaging · Semantic Segmentation · Computer Vision · RunPod

## Acknowledgments

This project was developed as part of a deep learning course using a provided U-Net reference implementation.

The MRI dataset is publicly available through Kaggle and originates from The Cancer Imaging Archive (TCIA).

The U-Net architecture was originally introduced by Olaf Ronneberger, Philipp Fischer, and Thomas Brox.

