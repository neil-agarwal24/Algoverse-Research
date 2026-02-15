# V-Net Implementation for nnU-Net - Quick Reference

## Files Created

### 1. V-Net Architecture
**Location:** `scripts/trainers/vnet_nnunet.py`
- Adapted V-Net (Milletari 2016) for nnU-Net v2 compatibility
- Accepts parameterized `input_channels` and `num_classes`
- Returns raw logits (no softmax) compatible with nnU-Net losses
- 45.6M parameters (vs ResEncUNet ~50-70M)

### 2. V-Net Trainer
**Location:** `scripts/trainers/nnUNetTrainerVNetCLDice.py`
- Inherits from `nnUNetTrainerCLDicePseudoDice` (same loss, early stopping, sampling)
- Overrides `build_network_architecture()` to use V-Net instead of ResEncUNet
- Deep supervision disabled (V-Net has no multi-scale outputs)
- Max epochs: 500 (early stopping active: patience=50, min_epochs=200, earliest stop at epoch 200)

### 3. Updated Exports
**Location:** `scripts/trainers/__init__.py`
- Added V-Net trainer to module exports

### 4. Installed to nnU-Net
**Location:** `~/.local/lib/python3.10/site-packages/nnunetv2/training/nnUNetTrainer/variants/vnet/`
- All trainer files copied for automatic discovery by nnU-Net CLI

## Verification

```bash
# Test V-Net architecture
python3 -c "
from scripts.trainers.vnet_nnunet import VNetForNNUNet
import torch
m = VNetForNNUNet(2, 2)
print('Output:', m(torch.randn(1, 2, 64, 192, 192)).shape)
"
# Expected: torch.Size([1, 2, 64, 192, 192])

# Test trainer import
python3 -c "
from scripts.trainers.nnUNetTrainerVNetCLDice import nnUNetTrainerVNetCLDice
print('Trainer:', nnUNetTrainerVNetCLDice.__name__)
print('Parent:', nnUNetTrainerVNetCLDice.__bases__[0].__name__)
"
# Expected: Trainer: nnUNetTrainerVNetCLDice, Parent: nnUNetTrainerCLDicePseudoDice
```

## Training Commands

### Setup Environment
```bash
cd /home/ubuntu/COSTA-NEW

# Set nnU-Net paths (required before training)
export nnUNet_raw="/home/ubuntu/COSTA-NEW/nnUNet_raw"
export nnUNet_preprocessed="/home/ubuntu/COSTA-NEW/nnUNet_preprocessed"
export nnUNet_results="/home/ubuntu/COSTA-NEW/nnUNet_results"
```

### Train V-Net on Dataset003, Fold 0
```bash
nnUNetv2_train 003 3d_fullres 0 \
  -tr nnUNetTrainerVNetCLDice \
  -p nnUNetResEncUNetPlans
```

**Key Points:**
- `-tr nnUNetTrainerVNetCLDice` specifies the V-Net trainer
- `-p nnUNetResEncUNetPlans` uses existing plans for patch size/spacing
  - The architecture section in plans is **IGNORED** (V-Net overrides it)
  - Only patch_size `[64, 192, 192]`, batch_size `2`, spacing are used
- Dataset `003` has 512 train, 56 test subjects
- Uses class weights `[1.0, 19.9]` from dataset.json
- Training runs at most 500 epochs with early stopping (likely stops 200-250)

### Results Location
```
nnUNet_results/Dataset003_BrainVessels568/
└── nnUNetTrainerVNetCLDice__nnUNetResEncUNetPlans__3d_fullres/
    └── fold_0/
        ├── checkpoint_best.pth
        ├── checkpoint_final.pth
        ├── checkpoint_latest.pth
        ├── progress.png
        ├── training_log_*.txt
        └── validation/
```

### Inference (After Training)
```bash
nnUNetv2_predict \
  -i /home/ubuntu/COSTA-NEW/nnUNet_raw/Dataset003_BrainVessels568/imagesTs \
  -o /home/ubuntu/COSTA-NEW/predictions_vnet_003 \
  -d 003 \
  -p nnUNetResEncUNetPlans \
  -tr nnUNetTrainerVNetCLDice \
  -c 3d_fullres \
  -f 0
```

**Note:** `-tr` flag is **required** for inference because V-Net's architecture is built by the trainer, not from plans.

### Compare to Baseline
```bash
# Your current best result (ResEncUNet baseline):
# Dataset003, fold_0, nnUNetTrainerCLDicePseudoDice
# Training EMA pseudo-Dice: 0.2609 at epoch 441 (early stopped)

# V-Net result will be in:
# Dataset003, fold_0, nnUNetTrainerVNetCLDice
# Compare progress.png and training_log files

# Note: Both trainers use EMA pseudo-Dice for early stopping,
# computed from training set predictions (not true validation).
```

## Architecture Comparison

| Feature | ResEncUNet (current) | V-Net (new) |
|---------|---------------------|-------------|
| Parameters | ~50-70M | ~45.6M |
| Stages | 6 | 5 |
| Features | [32,64,128,256,320,320] | [16,32,64,128,256] |
| Residual blocks | Up to 6 per stage | 1-3 per stage |
| Activation | LeakyReLU | ELU |
| Normalization | InstanceNorm3d | InstanceNorm3d |
| Deep supervision | Yes (multi-scale) | No (single-scale) |
| Kernel size | 3×3×3 | 5×5×5 (V-Net original) |

## Expected Outcomes

Based on analysis, V-Net will likely achieve:
- **Dice 0.20-0.26** (similar to ResEncUNet baseline: EMA pseudo-Dice 0.2609 at epoch 441)
- **Potentially faster convergence** (smaller model, early stopping active)
- **Lower memory** (45M vs 50-70M parameters)

**Note:** Baseline metric (0.2609) is the training EMA pseudo-Dice from ResEncUNet fold_0, not a held-out validation metric. This is used for early stopping in both trainers.

The comparison is scientifically fair because:
- Same preprocessing (nnUNet_preprocessed reused)
- Same loss functions (CE + Dice + clDice with same weights)
- Same data augmentation (nnU-Net framework)
- Same early stopping and class weights
- Only difference: architecture (ResEncUNet vs V-Net)

## Troubleshooting

### If nnUNetv2_train not found
```bash
pip3 install nnunetv2
```

### If NumPy errors
```bash
pip3 install 'numpy<2'
```

### If trainer not found
```bash
# Option 1: Re-copy trainer files to nnU-Net package
NNUNET_TRAINER_DIR=$(python3 -c "import nnunetv2, os; print(os.path.join(os.path.dirname(nnunetv2.__file__), 'training', 'nnUNetTrainer', 'variants', 'vnet'))")
mkdir -p "$NNUNET_TRAINER_DIR"
cp scripts/trainers/{vnet_nnunet.py,nnUNetTrainerVNetCLDice.py,soft_cldice_loss.py,nnUNetTrainerCLDicePseudoDice.py} "$NNUNET_TRAINER_DIR/"
touch "$NNUNET_TRAINER_DIR/__init__.py"

# Option 2: Use PYTHONPATH (less reliable)
export PYTHONPATH="/home/ubuntu/COSTA-NEW/scripts/trainers:$PYTHONPATH"
```

### Check training progress
```bash
tail -f nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerVNetCLDice__nnUNetResEncUNetPlans__3d_fullres/fold_0/training_log_*.txt
```

## How Early Stopping Works

**Configuration:**
- `min_epochs = 200` - No early stopping before epoch 200
- `patience = 50` - Stop if no improvement for 50 consecutive epochs
- `num_epochs = 500` - Hard maximum (unlikely to reach)

**Training Timeline:**
```
Epoch:  1 -------- 200 ------------ 250 --------------- 500
        |          |                |                   |
        Start      Early stop       Likely stop here    Hard max
                   eligible          (if no improvement) (unlikely)
```

**How it works:**
1. **Epochs 1-199:** Early stopping disabled, training continues regardless of performance
2. **Epoch 200+:** Early stopping activates
   - Tracks best EMA pseudo-Dice from training set predictions
   - If current EMA Dice > best: reset patience counter to 0
   - If current EMA Dice ≤ best: increment patience counter
3. **Stopping condition:** `patience_counter >= 50` (no improvement for 50 epochs)
4. **Expected outcome:** Most training runs stop between epochs 200-250
5. **Checkpoint saved:** Best model is saved when EMA Dice improves (not at stop time)

**Why this design:**
- Prevents premature stopping during initial learning phase (first 200 epochs)
- Allows ~50 epochs grace period for learning rate adjustments/fluctuations
- Hard max at 500 prevents runaway training if early stop fails
- EMA pseudo-Dice is computed from training set (not a held-out validation set)

**Example:** ResEncUNet baseline stopped at epoch 441 (min_epochs=200, patience=50, triggered at 441 after 50 epochs without improvement starting around epoch 391).

## Next Steps

1. **Set environment variables** (export nnUNet_raw, nnUNet_preprocessed, nnUNet_results)
2. **Start training** with the command above
3. **Monitor progress** via training_log or progress.png
4. **Compare results** with ResEncUNet baseline
5. **Run inference** on test set after training completes
6. **Evaluate** predictions vs test_labels_568/

---
Last updated: 2026-02-14
Implementation complete and verified.
