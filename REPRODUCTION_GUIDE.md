# Reproduction Guide: Brain Vessel Segmentation Training v4

## Overview

This guide reproduces the full training pipeline on a new machine.

**Training command:**
```bash
nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainerCLDicePseudoDice -p nnUNetResEncUNetPlans
```

**Hardware requirements:** GPU with ≥40GB VRAM (patch [128,256,256], batch 4). Tested on NVIDIA GH200 (98GB).

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/neil-agarwal24/Algoverse-Research.git
cd Algoverse-Research
git checkout training-v4-improvements

# 2. Run the setup script
chmod +x reproduce_training.sh
./reproduce_training.sh
```

---

## Manual Step-by-Step

### Step 1: Install Python Packages

```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install nnunetv2==2.1 dynamic-network-architectures==0.4.2
pip install numpy==1.26.4 nibabel==5.3.3 pandas tqdm scipy scikit-image connected-components-3d
```

### Step 2: Set Environment Variables

Add to `~/.bashrc` or export before running:

```bash
export nnUNet_raw="/path/to/your/nnUNet_raw"
export nnUNet_preprocessed="/path/to/your/nnUNet_preprocessed"
export nnUNet_results="/path/to/your/nnUNet_results"
```

### Step 3: Copy Custom Files into Installed nnUNet Package

The key modifications live in **two places** inside the installed nnunetv2 package. Find your site-packages:

```bash
SITE=$(python3 -c "import nnunetv2; print(nnunetv2.__path__[0])")
echo "nnunetv2 installed at: $SITE"
```

Copy the custom trainer and loss:

```bash
# From repo scripts/trainers/ → installed package
cp scripts/trainers/nnUNetTrainerCLDicePseudoDice.py "$SITE/training/nnUNetTrainer/"
cp scripts/trainers/soft_cldice_loss.py              "$SITE/training/loss/"

# Optional (V-Net trainer, not used for v4):
cp scripts/trainers/nnUNetTrainerVNetCLDice.py       "$SITE/training/nnUNetTrainer/"
cp scripts/trainers/vnet_nnunet.py                   "$SITE/training/nnUNetTrainer/"
```

### Step 4: Set Up Data Directories

```
nnUNet_raw/
  Dataset003_BrainVessels568/
    dataset.json              ← channel names, labels, etc.
    splits_final.json         ← train/val split
    subject_mapping.csv       ← subject ID mapping
    imagesTr/                 ← training images (NIfTI) — NOT in repo
    labelsTr/                 ← training labels (NIfTI) — NOT in repo

nnUNet_preprocessed/
  Dataset003_BrainVessels568/
    dataset.json
    dataset_fingerprint.json
    splits_final.json
    nnUNetResEncUNetPlans.json   ← modified plans (patch [128,256,256], batch 4)
    nnUNetPlans_3d_fullres/      ← preprocessed .b2nd files (~55GB)

nnUNet_results/
  Dataset003_BrainVessels568/    ← created by training
```

**The preprocessed data (~55GB) must be transferred from the source machine.** It cannot be regenerated without the raw NIfTI files.

### Step 5: Copy Plans JSON

The plans JSON is the most critical config file. It's already in the repo:

```bash
cp nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetResEncUNetPlans.json \
   "$nnUNet_preprocessed/Dataset003_BrainVessels568/"
```

### Step 6: Launch Training

```bash
nnUNetv2_train 003 3d_fullres 0 \
  -tr nnUNetTrainerCLDicePseudoDice \
  -p nnUNetResEncUNetPlans
```

Training logs go to: `$nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerCLDicePseudoDice__nnUNetResEncUNetPlans__3d_fullres/fold_0/`

---

## Files That Were Modified (vs stock nnUNet v2.1)

### 1. Custom Trainer: `nnUNetTrainerCLDicePseudoDice.py` (682 lines)
**Source:** `scripts/trainers/nnUNetTrainerCLDicePseudoDice.py`
**Install to:** `site-packages/nnunetv2/training/nnUNetTrainer/`

Key changes from stock `nnUNetTrainer`:
| Setting | Stock nnUNet | Our v4 |
|---------|-------------|--------|
| Optimizer | SGD(lr=0.01, momentum=0.99) | AdamW(lr=3e-4, wd=1e-4) |
| LR Schedule | PolyLR (power=0.9) | CosineAnnealingLR(T_max=1000, eta_min=1e-7) |
| Loss | CE + Dice | CE + Dice + clDice (warmup 30→80, weight 0→0.5) |
| CE class weight | Uncapped (was 19.9) | Capped at 5.0 |
| batch_dice | False | True |
| FG oversample | 0.50 | 0.67 |
| Gradient clipping | None | max_norm=1.0 |
| Early stopping | patience=50, min=200 | patience=100, min=250 |
| Augmentation | Default probabilities | All probabilities increased |
| torch.compile | Enabled | Removed |

### 2. Custom Loss: `soft_cldice_loss.py` (265 lines)
**Source:** `scripts/trainers/soft_cldice_loss.py`
**Install to:** `site-packages/nnunetv2/training/loss/`

Implements `SoftclDiceLoss` (soft skeleton via iterative morphological erosion, 10 iterations) and `DC_and_clDice_loss` (combines CE + Dice + clDice with warmup scheduling).

### 3. Plans JSON: `nnUNetResEncUNetPlans.json`
**Source:** `nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetResEncUNetPlans.json`

Key changes from auto-generated plans:
| Setting | Auto-generated | Our v4 |
|---------|---------------|--------|
| patch_size | [64, 192, 192] | [128, 256, 256] |
| batch_size | 2 | 4 |
| Last pool stride | [1, 2, 2] | [2, 2, 2] (isotropic) |

---

## Architecture Summary

- **Model:** ResidualEncoderUNet (from `dynamic-network-architectures==0.4.2`)
- **Stages:** 6, features [32, 64, 128, 256, 320, 320]
- **Blocks per stage:** [1, 3, 4, 6, 6, 6]
- **Block type:** BasicBlockD (Conv3d→InstanceNorm3d→LeakyReLU + residual skip)
- **Parameters:** 102.4M (390MB)
- **Deep supervision:** Yes (4 output scales)
- **Mixed precision:** AMP (autocast fp16 + GradScaler)

---

## Transferring Data Between Machines

### Option A: rsync (recommended for large data)
```bash
# From source machine:
rsync -avzP /home/ubuntu/COSTA-NEW/nnUNet_preprocessed/Dataset003_BrainVessels568/ \
  user@new-machine:/path/to/nnUNet_preprocessed/Dataset003_BrainVessels568/

# Transfer results/checkpoints too if you want to resume:
rsync -avzP /home/ubuntu/COSTA-NEW/nnUNet_results/Dataset003_BrainVessels568/ \
  user@new-machine:/path/to/nnUNet_results/Dataset003_BrainVessels568/
```

### Option B: tar + scp
```bash
# On source:
tar czf preprocessed_data.tar.gz -C /home/ubuntu/COSTA-NEW/nnUNet_preprocessed .
scp preprocessed_data.tar.gz user@new-machine:/path/to/

# On target:
tar xzf preprocessed_data.tar.gz -C /path/to/nnUNet_preprocessed/
```

### Data sizes
| Directory | Size |
|-----------|------|
| nnUNet_preprocessed/ | ~55 GB |
| nnUNet_raw/ | ~100 KB (metadata only, images not in tree) |
| nnUNet_results/ | ~5 GB (checkpoints + logs) |

---

## Monitoring Training

```bash
# Watch training log
tail -f $nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerCLDicePseudoDice__nnUNetResEncUNetPlans__3d_fullres/fold_0/training_log_*.txt

# Check GPU usage
nvidia-smi

# Plot comparison (if old logs exist)
python3 scripts/plot_comparison.py
```

---

## Post-Training Evaluation

```bash
# 1. Average best checkpoints
python3 scripts/average_checkpoints.py

# 2. Run inference + postprocessing + evaluation
python3 scripts/run_evaluation.py

# 3. Or manually:
#    Inference with TTA:
nnUNetv2_predict -i INPUT_DIR -o OUTPUT_DIR \
  -d 003 -tr nnUNetTrainerCLDicePseudoDice \
  -p nnUNetResEncUNetPlans -c 3d_fullres -f 0 \
  --disable_tta false

#    Postprocess:
python3 scripts/postprocess_vessels.py --input OUTPUT_DIR --output FINAL_DIR
```

---

## Package Versions (exact freeze)

Critical packages:
```
torch==2.7.0
torchvision==0.22.0
nnunetv2==2.1
dynamic-network-architectures==0.4.2
numpy==1.26.4
nibabel==5.3.3
batchgenerators==0.25.1
acvl-utils==0.2.5
scipy==1.15.3
scikit-image==0.25.2
connected-components-3d==3.26.1
blosc2==4.0.0
```

Full `pip freeze` saved in `requirements_full.txt`.
