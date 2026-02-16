# Brain Vessel Segmentation with nnU-Net + clDice

Deep learning pipeline for brain vessel segmentation from anatomical MRI (T1w + T2w) using a topology-preserving clDice loss on nnU-Net v2.1.

## Quick Start

```bash
# 1. Clone repo
git clone https://github.com/neil-agarwal24/Algoverse-Research.git
cd Algoverse-Research

# 2. Install PyTorch (adjust cu128 for your CUDA version)
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 3. Install all dependencies (pinned versions)
pip install -r requirements.txt

# 4. Optional: flash attention for faster training
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

### Tested Environment

| Component | Version |
|-----------|---------|
| Python | 3.10.12 |
| PyTorch | 2.7.0 |
| CUDA | 12.8 |
| cuDNN | 9.8.0 |
| nnU-Net | 2.1 |
| GPU | NVIDIA GH200 (98 GB VRAM) |

## Architecture

- **Model**: ResidualEncoderUNet (3D) — 6 stages, 102.4M parameters
- **Features**: [32, 64, 128, 256, 320, 320]
- **Input**: Dual-channel (T1w + T2w MRI), patch size [128, 256, 256]
- **Output**: Binary vessel segmentation
- **Batch size**: 4

Architecture is configured in `configs/nnUNetResEncUNetPlans.json`.

## Training Configuration (v4)

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW (lr=3e-4, wd=1e-4) |
| LR Schedule | CosineAnnealingLR (T_max=1000, eta_min=1e-7) |
| Loss | CE + Dice + clDice (weights: 1.0, 1.0, 0.5) |
| clDice warmup | Linear ramp epochs 30→80 |
| Foreground oversampling | 67% |
| Gradient clipping | max_norm=1.0 |
| Max epochs | 1000 |
| Early stopping | patience=100, min_epochs=250 |

Training hyperparameters are in `scripts/trainers/nnUNetTrainerCLDicePseudoDice.py` (lines 183–211).

## Repository Structure

```
.
├── train.py                          # Training entry point (replaces nnUNetv2_train)
├── predict.py                        # Inference entry point (replaces nnUNetv2_predict)
├── requirements.txt                  # Pinned package versions
├── configs/                          # Version-controlled nnU-Net configs
│   ├── nnUNetResEncUNetPlans.json    # Architecture + patch/batch config
│   ├── dataset.json                  # Labels, channels, class weights
│   ├── dataset_fingerprint.json      # Dataset intensity statistics
│   └── splits_final.json            # Train/val split
├── scripts/
│   ├── trainers/
│   │   ├── nnUNetTrainerCLDicePseudoDice.py  # Custom trainer (AdamW, clDice, etc.)
│   │   ├── soft_cldice_loss.py               # Soft clDice loss implementation
│   │   └── nnunet_patches.py                 # Runtime patches (PyTorch 2.7 compat)
│   ├── plot_comparison.py            # Training curve visualization
│   ├── create_nnunet_dataset.py      # Dataset creation from raw MRI
│   ├── registration.py               # MRI registration pipeline
│   ├── match_subjects.py             # T1/T2/MRA subject matching
│   └── ...
└── _anat2vessels_README.md           # Original anat2vessels reference
```

## Usage

### Training

```bash
# Standard training
python train.py --data /path/to/COSTA-NEW

# Continue from checkpoint
python train.py --data /path/to/COSTA-NEW --continue_training

# Validation only
python train.py --data /path/to/COSTA-NEW --val
```

The `--data` directory must contain:
```
COSTA-NEW/
├── nnUNet_preprocessed/Dataset003_BrainVessels568/   # Preprocessed .b2nd data
├── nnUNet_raw/Dataset003_BrainVessels568/            # Raw NIfTI images
└── nnUNet_results/                                    # Checkpoints & logs (created)
```

Config files from `configs/` are automatically synced to the data directory if missing.

### Inference

```bash
python predict.py --data /path/to/COSTA-NEW -i INPUT_DIR -o OUTPUT_DIR

# With test-time augmentation
python predict.py --data /path/to/COSTA-NEW -i INPUT_DIR -o OUTPUT_DIR --tta
```

### Monitoring Training

```bash
# Plot training curves
python scripts/plot_comparison.py --data /path/to/COSTA-NEW

# Tail the training log
tail -f /path/to/COSTA-NEW/training_v4.log
```

## How It Works

**No library modifications required.** All customizations are applied at runtime:

1. `train.py` applies monkey-patches (PyTorch 2.7 compat, blosc2 dataset loading) before importing nnU-Net
2. Registers custom trainer & loss modules in `sys.modules`
3. Loads architecture config from `configs/nnUNetResEncUNetPlans.json`
4. Instantiates trainer directly (bypasses nnU-Net CLI class lookup)

The trainer overrides nnU-Net defaults:
- SGD → **AdamW** with cosine LR scheduling
- Standard Dice+CE → **Dice + CE + clDice** with warmup
- Default augmentation → **stronger rotation/scale/noise** for vessel structures

## Data Requirements

- **T1-weighted MRI** (anatomical)
- **T2-weighted MRI** (anatomical)
- **MRA scans** (for generating ground truth vessel masks via COSTA)
- Dataset: IXI (https://brain-development.org/ixi-dataset/)

## Key Concepts

### clDice Loss (Topology Preservation)
Soft clDice computes vessel skeletons via iterative morphological operations and optimizes for centerline overlap — preserving vessel connectivity that standard Dice misses.

### Runtime Patches
Instead of editing installed nnU-Net files, `nnunet_patches.py` applies two fixes at import time:
- **PolyLR patch**: PyTorch 2.7 removed the `verbose` parameter from LR schedulers
- **Blosc2 patch**: Enables reading `.b2nd` format preprocessed data

## Acknowledgments

- Original anat2vessels: Gilmore et al., 2025
- nnU-Net framework: Isensee et al., 2021
- clDice loss: Shit et al., 2021 (CVPR)
