# Investigating Class Granularity in Historical Aerial Image Segmentation: A Comparative Analysis of CNN and Transformer-based Models

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MMSegmentation](https://img.shields.io/badge/MMSegmentation-1.2.2-informational.svg)](https://github.com/open-mmlab/mmsegmentation)
[![DOI](https://img.shields.io/badge/DOI-10.1080%2F01431161.2026.2660253-blue.svg)](https://doi.org/10.1080/01431161.2026.2660253)
[![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-Model_Zoo-yellow.svg)](https://huggingface.co/samedozdemir/mmseghistoric)

Official configuration files, data preparation utilities, evaluation scripts, and quantitative result summaries for the published study:

> **Investigating class granularity in historical aerial image segmentation: a comparative analysis of CNN and transformer-based models**  
> Mustafa Dihkan<sup>a</sup>, Zeynep Akbulut<sup>b</sup>\*, Gülsena Güler<sup>a</sup>, Samed Özdemir<sup>b</sup>, and Fevzi Karsli<sup>a</sup>  
> *International Journal of Remote Sensing*, Vol. 47, No. 11, pp. 4934–4964, 2026. DOI: [`10.1080/01431161.2026.2660253`](https://doi.org/10.1080/01431161.2026.2660253)  
> <sup>a</sup> Department of Geomatics Engineering, Faculty of Engineering, Karadeniz Technical University, Trabzon, 61080, Turkey  
> <sup>b</sup> Department of Geomatics Engineering, Faculty of Engineering and Natural Sciences, Gumushane University, Gumushane, 29100, Turkey  
> \* Corresponding author: `zeynepakbulut@gumushane.edu.tr`

---

## Overview

This repository provides the reproducible experimental pipeline built on [OpenMMLab MMSegmentation](https://github.com/open-mmlab/mmsegmentation) (`v1.2.2`) to evaluate how convolutional neural network (CNN) and Vision Transformer architectures respond to increasing semantic class granularity on panchromatic historical aerial imagery (1960, Turkey; Zeiss RMK A camera at 1:35,000 scale, scanned at 3600 dpi / 7 μm, orthorectified to UTM Zone 32N at 2 m ground sampling distance).

Seven semantic segmentation architectures—four CNN-based (**PSPNet**, **DeepLabv3+**, **HRNet**, **ConvNeXt**) and three Transformer-based (**ViT**, **Swin Transformer**, **BEiT**)—are systematically compared across three nested classification granularities:

1. **Binary (2-class):** Ground vs. Non-Ground (Above-Ground)
2. **Three-class (3-class):** Ground, Vegetation, Building
3. **Five-class (5-class):** Building, Vegetation, Farmland, Road, Ground

> **Pre-trained Weights & Reproducibility:** All 21 trained, inference-ready checkpoints (optimizer states stripped; verified with `weights_only=True`) are publicly hosted on Hugging Face Hub at **[`samedozdemir/mmseghistoric`](https://huggingface.co/samedozdemir/mmseghistoric)**. Raw historical aerial imagery is not distributed in this repository due to data access restrictions (GDM); all experiments can be evaluated with the released checkpoints or retrained from official pre-trained backbones using the configurations under [`configs/`](configs/).

---

## Repository Structure

```text
mmseghistoric/
├── assets/                          # Summary figures (class distribution, confusion matrices, qualitative grids)
├── configs/
│   ├── _base_/
│   │   ├── default_runtime.py       # Shared MMEngine runtime and TTA settings
│   │   ├── datasets/                # BaseSegDataset configs for 2-, 3-, and 5-class splits
│   │   ├── models/                  # Base MMSegmentation architecture definitions
│   │   └── schedules/               # 20,000-iteration training schedule
│   ├── cnn/                         # PSPNet, DeepLabv3+, HRNet, ConvNeXt (2/3/5-class)
│   └── transformer/                 # ViT, SwinT, BEiT (2/3/5-class)
├── results/                         # Class-wise metrics, complexity, and bootstrap CI CSV tables
├── scripts/
│   ├── data_preparation/            # Class remapping, tiling, splitting, stats, class distribution
│   └── evaluation/                  # Metrics, confusion matrices, Friedman/Wilcoxon tests, log plots
├── CITATION.cff
├── LICENSE
├── environment.yml
└── requirements.txt
```

---

## Architectures and Configurations

All models were trained for 20,000 iterations on 256×256 pixel tiles using random horizontal flipping (`p=0.5`), random rotation (`±30°`), and photometric distortion (`brightness_delta=32`, `contrast_range=(0.5, 1.5)`), and evaluated with horizontal-flip Test-Time Augmentation (TTA). For SwinT-L and BEiT-L, batch size was set to 2 to fit within 12 GB GPU memory (NVIDIA GeForce RTX 3060, Intel i5 11th Gen CPU, 32 GB RAM, Ubuntu 24.04 LTS).

| Model | Family | Backbone | Decoder | Pre-training | Batch Size | Optimizer | LR | 2-Class (Config / Weights) | 3-Class (Config / Weights) | 5-Class (Config / Weights) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSPNet** | CNN | ResNet-50 | PSPHead | ImageNet-1K | 8 | SGD | `1e-2` | [cfg](configs/cnn/pspnet/pspnet_r50-d8_20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/pspnet/pspnet_r50-d8_20k_historic-256x256_2class.pth) | [cfg](configs/cnn/pspnet/pspnet_r50-d8_20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/pspnet/pspnet_r50-d8_20k_historic-256x256_3class.pth) | [cfg](configs/cnn/pspnet/pspnet_r50-d8_20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/pspnet/pspnet_r50-d8_20k_historic-256x256_5class.pth) |
| **DeepLabv3+** | CNN | ResNet-50 | DepthwiseSeparableASPPHead | ImageNet-1K | 8 | SGD | `1e-2` | [cfg](configs/cnn/deeplabv3plus/deeplabv3plus_r50-d8_20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/deeplabv3plus/deeplabv3plus_r50-d8_20k_historic-256x256_2class.pth) | [cfg](configs/cnn/deeplabv3plus/deeplabv3plus_r50-d8_20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/deeplabv3plus/deeplabv3plus_r50-d8_20k_historic-256x256_3class.pth) | [cfg](configs/cnn/deeplabv3plus/deeplabv3plus_r50-d8_20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/deeplabv3plus/deeplabv3plus_r50-d8_20k_historic-256x256_5class.pth) |
| **HRNet** | CNN | HRNetV2-W18 | FCNHead | ImageNet-1K | 8 | SGD | `1e-2` | [cfg](configs/cnn/hrnet/fcn_hr18_20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/hrnet/fcn_hr18_20k_historic-256x256_2class.pth) | [cfg](configs/cnn/hrnet/fcn_hr18_20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/hrnet/fcn_hr18_20k_historic-256x256_3class.pth) | [cfg](configs/cnn/hrnet/fcn_hr18_20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/hrnet/fcn_hr18_20k_historic-256x256_5class.pth) |
| **ConvNeXt** | CNN | ConvNeXt-L | UPerHead | ImageNet-21K | 8 | AdamW (AMP) | `6e-5` | [cfg](configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_2class.pth) | [cfg](configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_3class.pth) | [cfg](configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.pth) |
| **ViT** | Transformer | ViT-B/16 | UPerHead + MLN | ImageNet-1K | 8 | AdamW | `6e-5` | [cfg](configs/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_2class.pth) | [cfg](configs/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_3class.pth) | [cfg](configs/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_5class.pth) |
| **SwinT** | Transformer | Swin-L | UPerHead | ImageNet-21K | 2 | AdamW | `6e-5` | [cfg](configs/transformer/swin/upernet_swin-large_20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/swin/upernet_swin-large_20k_historic-256x256_2class.pth) | [cfg](configs/transformer/swin/upernet_swin-large_20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/swin/upernet_swin-large_20k_historic-256x256_3class.pth) | [cfg](configs/transformer/swin/upernet_swin-large_20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/swin/upernet_swin-large_20k_historic-256x256_5class.pth) |
| **BEiT** | Transformer | BEiT-L | UPerHead + F2P | ImageNet-21K | 2 | AdamW (AMP) | `6e-5` | [cfg](configs/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_2class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_2class.pth) | [cfg](configs/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_3class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_3class.pth) | [cfg](configs/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_5class.py) · [pth](https://huggingface.co/samedozdemir/mmseghistoric/resolve/main/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_5class.pth) |

---

## Dataset Preparation and Expected Format

The historical aerial dataset used in this study consists of 500 padded tiles of size 256×256 pixels, split randomly (`seed=42`) into **350 training (70%)**, **75 validation (15%)**, and **75 test (15%)** tiles.

### Expected Directory Layout

Place prepared tiles under `data/historic/` relative to the repository root:

```text
data/historic/
├── 256x256_2class/
│   ├── train/            # 256x256 PNG images (3-channel duplicated grayscale or grayscale)
│   ├── train_label/      # 256x256 single-channel uint8 PNG masks (IDs: 0, 1; ignore: 255)
│   ├── val/
│   ├── val_label/
│   ├── test/
│   └── test_label/
├── 256x256_3class/       # Same structure (IDs: 0, 1, 2; ignore: 255)
└── 256x256_5class/       # Same structure (IDs: 0, 1, 2, 3, 4; ignore: 255)
```

### Class Granularity and Label ID Mapping

Unlabeled regions and padding borders are encoded as `255` (`ignore_index=255`).

| Granularity | Class ID | Class Name | Aggregated Original Classes | RGB Visualization Color |
| :--- | :---: | :--- | :--- | :--- |
| **5-Class** | `0` | Building | Building | `(255, 0, 0)` |
| | `1` | Vegetation | Vegetation | `(0, 128, 0)` |
| | `2` | Farmland | Farmland | `(255, 128, 0)` |
| | `3` | Road | Road | `(0, 0, 128)` |
| | `4` | Ground | Ground | `(0, 255, 128)` |
| **3-Class** | `0` | Ground | Ground, Road, Farmland | `(0, 255, 128)` |
| | `1` | Vegetation | Vegetation | `(0, 128, 0)` |
| | `2` | Building | Building | `(255, 0, 0)` |
| **2-Class** | `0` | Ground | Ground, Road, Farmland | `(0, 255, 128)` |
| | `1` | Non-Ground (Above-Ground) | Building, Vegetation | `(255, 0, 0)` |

<p align="center">
  <img src="assets/class_distribution.png" alt="Class distribution across train, validation, and test splits" width="80%">
</p>

### Data Preparation Pipeline

```bash
# 1. Aggregate 5-class masks into 3-class and 2-class masks
python scripts/data_preparation/remap_classes.py \
    --input-dir raw_data/labels_5class \
    --output-3class raw_data/labels_3class \
    --output-2class raw_data/labels_2class

# 2. Tile images (pad_val=0) and label masks (pad_val=255) into 256x256 patches
python scripts/data_preparation/tile_images.py \
    --input-dir raw_data/images \
    --output-dir tiled/images --tile-size 256 --mode rgb

python scripts/data_preparation/tile_images.py \
    --input-dir raw_data/labels_5class \
    --output-dir tiled/labels_5class --tile-size 256 --mode mask --pad-val 255

# 3. Create 70/15/15 train/val/test split (seed=42)
python scripts/data_preparation/split_dataset.py \
    --img-dir tiled/images \
    --label-dir tiled/labels_5class \
    --output-dir data/historic/256x256_5class \
    --seed 42

# 4. (Optional) Compute image normalization statistics and class distributions
python scripts/data_preparation/compute_image_stats.py \
    --input-dir data/historic/256x256_5class/train

python scripts/data_preparation/analyze_class_distribution.py \
    --dataset-dir data/historic/256x256_5class \
    --num-classes 5 \
    --output-dir outputs/class_distribution
```

---

## Installation and Environment Setup

Experiments were executed with **Python 3.8.12**, **PyTorch 1.11.0 (CUDA 11.3)**, **TorchVision 0.12.0**, **MMEngine 0.10.7**, **MMCV 2.0.1**, **MMSegmentation 1.2.2**, and **MMPretrain** (required for `mmpretrain.ConvNeXt`). No custom dataset classes or modified network layers are required—all configurations use MMSegmentation's built-in `BaseSegDataset` and standard model implementations.

```bash
# 1. Create and activate the Conda environment
conda create -n mmseghistoric python=3.8.12 -y
conda activate mmseghistoric

# 2. Install PyTorch matching your CUDA toolkit (example: CUDA 11.3)
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

# 3. Install OpenMMLab stack
pip install openmim
mim install mmengine==0.10.7
mim install mmcv==2.0.1
mim install mmsegmentation==1.2.2
mim install "mmpretrain>=1.0.0"

# 4. Install auxiliary analysis and visualization packages
pip install -r requirements.txt

# 5. Clone OpenMMLab MMSegmentation v1.2.2 for train.py, test.py, and model converters
git clone --branch v1.2.2 --depth 1 https://github.com/open-mmlab/mmsegmentation.git ../mmsegmentation
```

> **MMCV Version Compatibility Note:** MMSegmentation `1.2.2` enforces `mmcv < 2.2.0` in `mmseg/__init__.py`. Installing `mmcv==2.0.1` avoids any version conflict without modifying upstream source code. If a newer `mmcv>=2.2.0` build is used in your environment, adjust the upper-bound version check in `mmseg/__init__.py`.

### Pre-trained Backbone Preparation

- **PSPNet, DeepLabv3+, HRNet, ConvNeXt-L, Swin-L:** Pre-trained weights are downloaded automatically from official OpenMMLab URLs specified in the configuration files.
- **ViT-B/16 (ImageNet-1K)** and **BEiT-L (ImageNet-21K):** Convert the official checkpoints using MMSegmentation's model converters prior to training:

```bash
mkdir -p pretrain

# ViT-B/16 (timm)
python ../mmsegmentation/tools/model_converters/vit2mmseg.py \
    https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth \
    pretrain/vit_base_patch16_224.pth

# BEiT-L (Microsoft official release)
python ../mmsegmentation/tools/model_converters/beit2mmseg.py \
    https://conversationhub.blob.core.windows.net/beit-share-public/beit/beit_large_patch16_224_pt22k_ft22k.pth \
    pretrain/beit_large_patch16_224_pt22k_ft22k.pth
```

---

## Training, Inference, and Evaluation

Run all commands from the root directory of this repository (`mmseghistoric/`).

### Training

```bash
# Example 1: ConvNeXt-L (5-class)
python ../mmsegmentation/tools/train.py \
    configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.py \
    --work-dir work_dirs/convnext_5class

# Example 2: ViT-B/16 (5-class, supplying converted pre-trained backbone)
python ../mmsegmentation/tools/train.py \
    configs/transformer/vit/upernet_vit-b16-ln-mln_20k_historic-256x256_5class.py \
    --work-dir work_dirs/vit_5class \
    --cfg-options model.pretrained=pretrain/vit_base_patch16_224.pth

# Example 3: BEiT-L (5-class, supplying converted pre-trained backbone)
python ../mmsegmentation/tools/train.py \
    configs/transformer/beit/upernet_beit-large_amp-20k_historic-256x256_5class.py \
    --work-dir work_dirs/beit_5class \
    --cfg-options \
      model.backbone.init_cfg.type=Pretrained \
      model.backbone.init_cfg.checkpoint=pretrain/beit_large_patch16_224_pt22k_ft22k.pth
```

### Inference with Pre-trained Study Checkpoints (Hugging Face)

Download any of the 21 trained checkpoints from [`samedozdemir/mmseghistoric`](https://huggingface.co/samedozdemir/mmseghistoric) (SHA256 checksums are provided in `SHA256SUMS.txt` on the Hub) and run evaluation with horizontal-flip Test-Time Augmentation (TTA):

```bash
# Download a trained checkpoint (example: ConvNeXt-L 5-class)
pip install huggingface_hub
hf download samedozdemir/mmseghistoric \
    cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.pth \
    --local-dir checkpoints/

# Run evaluation with TTA and export predicted class-index PNG masks
python ../mmsegmentation/tools/test.py \
    configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.py \
    checkpoints/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.pth \
    --tta \
    --cfg-options \
      test_evaluator.keep_results=True \
      test_evaluator.output_dir=work_dirs/convnext_5class/masks
```

### Accuracy Evaluation, Confusion Matrices, and Error Maps

```bash
python scripts/evaluation/evaluate_predictions.py \
    --pred-dir work_dirs/convnext_5class/masks \
    --gt-dir data/historic/256x256_5class/test_label \
    --output-dir outputs/eval_convnext_5class \
    --num-classes 5
```

### Non-Parametric Statistical Significance Analysis (Friedman + Wilcoxon)

```bash
python scripts/evaluation/statistical_tests.py \
    --gt-dir data/historic/256x256_5class/test_label \
    --num-classes 5 \
    --output-dir outputs/stats_5class \
    --model PSPNet=work_dirs/pspnet_5class/masks \
    --model DeepLabv3+=work_dirs/deeplabv3plus_5class/masks \
    --model HRNet=work_dirs/hrnet_5class/masks \
    --model ConvNeXt=work_dirs/convnext_5class/masks \
    --model ViT=work_dirs/vit_5class/masks \
    --model SwinT=work_dirs/swin_5class/masks \
    --model BEiT=work_dirs/beit_5class/masks
```

### Computational Complexity Benchmarking (FLOPs, Parameters, FPS)

```bash
# Parameter count and GFLOPs at 256x256 input resolution
python ../mmsegmentation/tools/analysis_tools/get_flops.py \
    configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.py \
    --shape 256 256

# Inference throughput (FPS)
python ../mmsegmentation/tools/analysis_tools/benchmark.py \
    configs/cnn/convnext/upernet_convnext-large_amp-20k_historic-256x256_5class.py \
    work_dirs/convnext_5class/iter_20000.pth
```

### Training Curve Visualization

```bash
python scripts/evaluation/plot_training_curves.py \
    --log-file work_dirs/convnext_5class/<timestamp>/vis_data/<timestamp>.json \
    --output-dir outputs/curves \
    --name ConvNeXt_5class
```

---

## Quantitative Results Summary

Complete class-wise precision, recall, F1-score, IoU, overall accuracy (OA), and bootstrap 95% confidence intervals are provided in [`results/`](results/):

- [`results/metrics_2class.csv`](results/metrics_2class.csv)
- [`results/metrics_3class.csv`](results/metrics_3class.csv)
- [`results/metrics_5class.csv`](results/metrics_5class.csv)
- [`results/model_complexity.csv`](results/model_complexity.csv)
- [`results/detailed_bootstrap_stats.csv`](results/detailed_bootstrap_stats.csv)

### Mean Performance Across Class Granularity Levels

| Model | 2-Class Mean F1 / IoU | 2-Class OA | 3-Class Mean F1 / IoU | 3-Class OA | 5-Class Mean F1 / IoU | 5-Class OA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSPNet** | 0.952 / 0.909 | 0.956 | 0.861 / 0.777 | 0.954 | 0.755 / 0.624 | 0.858 |
| **DeepLabv3+** | 0.945 / 0.905 | 0.954 | 0.861 / 0.778 | 0.954 | 0.761 / 0.631 | 0.853 |
| **HRNet** | 0.953 / 0.910 | 0.956 | 0.874 / 0.794 | 0.955 | 0.768 / 0.640 | 0.860 |
| **ConvNeXt** | 0.958 / 0.920 | **0.962** | **0.902** / **0.831** | 0.961 | **0.803** / **0.682** | **0.873** |
| **ViT** | 0.957 / 0.917 | 0.960 | 0.877 / 0.799 | 0.958 | 0.754 / 0.623 | 0.847 |
| **SwinT** | **0.959** / **0.921** | **0.962** | 0.899 / 0.827 | **0.962** | 0.784 / 0.660 | 0.862 |
| **BEiT** | 0.958 / 0.920 | **0.962** | 0.897 / 0.825 | **0.962** | 0.775 / 0.650 | 0.866 |

### Per-Class F1 / IoU in the Five-Class Setting

| Model | Building (F1 / IoU) | Vegetation (F1 / IoU) | Farmland (F1 / IoU) | Road (F1 / IoU) | Ground (F1 / IoU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PSPNet** | 0.662 / 0.495 | 0.941 / 0.889 | 0.728 / 0.573 | 0.581 / 0.409 | 0.860 / 0.755 |
| **DeepLabv3+** | 0.711 / 0.551 | 0.943 / 0.893 | 0.716 / 0.558 | 0.582 / 0.411 | 0.853 / 0.744 |
| **HRNet** | 0.720 / 0.563 | 0.940 / 0.886 | 0.746 / 0.594 | 0.573 / 0.400 | 0.860 / 0.755 |
| **ConvNeXt** | **0.779** / **0.638** | 0.948 / 0.900 | **0.760** / **0.613** | **0.654** / **0.485** | **0.873** / **0.775** |
| **ViT** | 0.713 / 0.554 | 0.947 / 0.899 | 0.707 / 0.547 | 0.558 / 0.387 | 0.845 / 0.731 |
| **SwinT** | 0.758 / 0.611 | 0.947 / 0.900 | 0.742 / 0.590 | 0.616 / 0.445 | 0.859 / 0.752 |
| **BEiT** | 0.712 / 0.562 | **0.950** / **0.905** | 0.744 / 0.593 | 0.596 / 0.424 | 0.865 / 0.763 |

### Computational Complexity (Five-Class Task, 256×256 Input)

| Model | Training Time | Parameters (M) | GFLOPs | Inference Speed (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| **PSPNet** | 1h 48m | 46.604 | 44.698 | 57.69 |
| **DeepLabv3+** | 2h 01m | 41.218 | 44.127 | 51.30 |
| **HRNet** | 48m | 9.637 | 4.648 | 36.30 |
| **ConvNeXt** | 2h 50m | 233 | 98.144 | 31.36 |
| **ViT** | 3h 01m | 142 | 107 | 31.32 |
| **SwinT** | 2h 50m | 232 | 117 | 22.66 |
| **BEiT** | 2h 40m | 437 | 302 | 12.79 |

### Key Findings

- Increasing class granularity from 3 to 5 classes reduced mean F1-score by up to 0.123 and mean IoU by up to 0.176 across architectures.
- Across the 3-class and 5-class settings, **ConvNeXt**, **SwinT**, and **BEiT** formed the upper-performing cluster (pairwise Wilcoxon signed-rank tests between ConvNeXt vs. SwinT and SwinT vs. BEiT were non-significant at α = 0.05), while differing significantly from the earlier CNN baselines (PSPNet, DeepLabv3+, HRNet).
- **ConvNeXt** achieved the highest class-wise F1 and IoU on the structurally complex **Building** (0.779 / 0.638) and **Road** (0.654 / 0.485) categories in the 5-class task while maintaining lower computational cost (98.1 GFLOPs, 31.36 FPS) than SwinT (117 GFLOPs, 22.66 FPS) and BEiT (302 GFLOPs, 12.79 FPS).

### Normalized Confusion Matrices (Five-Class)

<p align="center">
  <img src="assets/confusion_matrices_5class.png" alt="Normalized confusion matrices for 5-class segmentation" width="95%">
</p>

Additional confusion matrices and qualitative comparisons are stored in [`assets/`](assets/):
- Confusion matrices: [2-class](assets/confusion_matrices_2class.png), [3-class](assets/confusion_matrices_3class.png), [5-class](assets/confusion_matrices_5class.png)
- Qualitative comparisons: [2-class](assets/qualitative_2class.png), [3-class](assets/qualitative_3class.png), [5-class](assets/qualitative_5class.png)

---

## Data Availability

The historical panchromatic aerial imagery dataset was obtained from the General Directorate of Mapping (GDM), Turkey, and is available only with permission from GDM.

---

## Related Repositories and Frameworks

This repository builds upon OpenMMLab and the official implementations and pre-trained backbones of the evaluated architectures and annotation tools:

### Core Frameworks and Annotation Tools
- **MMSegmentation (`v1.2.2`):** [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) — semantic segmentation toolbox and benchmark used for all training, inference, TTA, and complexity measurements.
- **MMEngine:** [open-mmlab/mmengine](https://github.com/open-mmlab/mmengine) — foundational training loop, runner, and configuration engine.
- **MMCV:** [open-mmlab/mmcv](https://github.com/open-mmlab/mmcv) — computer vision operations and data loading utilities.
- **MMPretrain:** [open-mmlab/mmpretrain](https://github.com/open-mmlab/mmpretrain) — provides the `mmpretrain.ConvNeXt` backbone implementation and pre-trained ImageNet-21K checkpoints.
- **PyTorch Image Models (`timm`):** [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) — source of the pre-trained ViT-B/16 checkpoint converted via `vit2mmseg.py`.
- **LabelMe:** [wkentaro/labelme](https://github.com/wkentaro/labelme) — graphical image annotation tool used for manual five-class ground-truth labeling.

### Official Architecture Repositories
- **PSPNet:** [hszhao/PSPNet](https://github.com/hszhao/PSPNet) (Zhao et al., CVPR 2017)
- **DeepLabv3+:** [tensorflow/models — research/deeplab](https://github.com/tensorflow/models/tree/master/research/deeplab) (Chen et al., ECCV 2018)
- **HRNet:** [HRNet/HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) (Sun et al., CVPR 2019; Wang et al., TPAMI 2020)
- **ConvNeXt:** [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) (Liu et al., CVPR 2022)
- **Vision Transformer (ViT):** [google-research/vision_transformer](https://github.com/google-research/vision_transformer) (Dosovitskiy et al., ICLR 2021)
- **Swin Transformer:** [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer) (Liu et al., ICCV 2021)
- **BEiT:** [microsoft/unilm — beit](https://github.com/microsoft/unilm/tree/master/beit) (Bao et al., ICLR 2022)
- **UPerNet:** [CSAILVision/unifiedparsing](https://github.com/CSAILVision/unifiedparsing) (Xiao et al., ECCV 2018)

---

## Citation

If you use these configurations, evaluation scripts, or reported findings in your research, please cite our paper as well as OpenMMLab MMSegmentation:

### This Study

```bibtex
@article{Dihkan03062026,
  author    = {Dihkan, Mustafa and Akbulut, Zeynep and G{\"u}ler, G{\"u}lsena and {\"O}zdemir, Samed and Karsli, Fevzi},
  title     = {Investigating class granularity in historical aerial image segmentation: a comparative analysis of CNN and transformer-based models},
  journal   = {International Journal of Remote Sensing},
  volume    = {47},
  number    = {11},
  pages     = {4934--4964},
  year      = {2026},
  publisher = {Taylor \& Francis},
  doi       = {10.1080/01431161.2026.2660253},
  url       = {https://doi.org/10.1080/01431161.2026.2660253},
  eprint    = {https://doi.org/10.1080/01431161.2026.2660253}
}
```

### OpenMMLab MMSegmentation

```bibtex
@misc{mmseg2020,
  title        = {{MMSegmentation}: OpenMMLab Semantic Segmentation Toolbox and Benchmark},
  author       = {MMSegmentation Contributors},
  howpublished = {\url{https://github.com/open-mmlab/mmsegmentation}},
  year         = {2020}
}
```

---

## License

This repository is released under the [Apache-2.0 License](LICENSE), consistent with OpenMMLab MMSegmentation.
