#!/usr/bin/env python3
"""Plot comparison of old (dice~0.26) vs current v4 training runs."""

import argparse
import re
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np

def parse_log(log_path):
    """Parse training log to extract epoch metrics."""
    epochs = []
    train_losses = []
    val_losses = []
    train_dices = []
    val_dices = []
    lrs = []
    
    current_epoch = None
    current_lr = None
    
    with open(log_path, 'r') as f:
        for line in f:
            # Parse epoch number
            m = re.search(r'Epoch (\d+)\s*$', line)
            if m:
                current_epoch = int(m.group(1))
                # Skip epoch 1000 (early stopping artifact)
                if current_epoch >= 1000:
                    current_epoch = None
                continue
            
            if current_epoch is None:
                continue
            
            # Parse learning rate
            m = re.search(r'Current learning rate:\s*([\d.e\-]+)', line)
            if m:
                current_lr = float(m.group(1))
                continue
            
            # Parse train loss
            m = re.search(r'train_loss:\s*([\d.e\-]+)', line)
            if m:
                tl = float(m.group(1))
                continue
            
            # Parse val loss 
            m = re.search(r'val_loss:\s*([\d.e\-]+)', line)
            if m:
                vl = float(m.group(1))
                continue
            
            # Parse train pseudo dice
            m = re.search(r'train_pseudo_dice:\s*([\d.]+)', line)
            if m:
                td = float(m.group(1))
                continue
            
            # Parse val pseudo dice
            m = re.search(r'val_pseudo_dice:\s*([\d.]+)', line)
            if m:
                vd = float(m.group(1))
                
                # We have all metrics for this epoch
                epochs.append(current_epoch)
                train_losses.append(tl)
                val_losses.append(vl)
                train_dices.append(td)
                val_dices.append(vd)
                lrs.append(current_lr if current_lr else 0)
                current_epoch = None
                continue
    
    return {
        'epochs': np.array(epochs),
        'train_loss': np.array(train_losses),
        'val_loss': np.array(val_losses), 
        'train_dice': np.array(train_dices),
        'val_dice': np.array(val_dices),
        'lr': np.array(lrs)
    }


# Parse both logs
parser = argparse.ArgumentParser(description='Plot training comparison')
parser.add_argument('--data', required=True, help='Path to data root (COSTA-NEW)')
args = parser.parse_args()

base = f"{args.data}/nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerCLDicePseudoDice__nnUNetResEncUNetPlans__3d_fullres"

old = parse_log(f"{base}/fold_0_old_dice026/training_log_2026_2_3_06_27_32.txt")
v4 = parse_log(f"{base}/fold_0/training_log_2026_2_15_19_59_23.txt")

print(f"Old run: {len(old['epochs'])} epochs (0-{old['epochs'][-1]}), best val dice: {old['val_dice'].max():.4f}")
print(f"V4 run:  {len(v4['epochs'])} epochs (0-{v4['epochs'][-1]}), best val dice: {v4['val_dice'].max():.4f}")

# Create comparison plot
fig, axes = plt.subplots(2, 2, figsize=(20, 14))
fig.suptitle('Training Comparison: Old (dice~0.26, early stopped @ 441) vs V4 (current)', 
             fontsize=16, fontweight='bold')

# --- Plot 1: Val Pseudo Dice ---
ax = axes[0, 0]
ax.plot(old['epochs'], old['val_dice'], color='#e74c3c', alpha=0.4, linewidth=1, label='Old: val dice (raw)')
ax.plot(v4['epochs'], v4['val_dice'], color='#2ecc71', alpha=0.6, linewidth=1.5, label='V4: val dice (raw)')

# Smoothed (EMA) versions
def ema(data, alpha=0.1):
    result = np.zeros_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
    return result

if len(old['val_dice']) > 5:
    ax.plot(old['epochs'], ema(old['val_dice']), color='#e74c3c', linewidth=2.5, label='Old: val dice (EMA)')
if len(v4['val_dice']) > 5:
    ax.plot(v4['epochs'], ema(v4['val_dice']), color='#2ecc71', linewidth=2.5, label='V4: val dice (EMA)')

ax.axhline(y=0.26, color='#e74c3c', linestyle='--', alpha=0.5, label='Old best (~0.26)')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Pseudo Dice', fontsize=12)
ax.set_title('Validation Dice Score', fontsize=14)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim([0, 0.45])
ax.grid(True, alpha=0.3)

# --- Plot 2: Val Pseudo Dice (zoomed to first 100 epochs) ---
ax = axes[0, 1]
mask_old = old['epochs'] <= 100
mask_v4 = v4['epochs'] <= 100
ax.plot(old['epochs'][mask_old], old['val_dice'][mask_old], color='#e74c3c', alpha=0.5, linewidth=1.5, label='Old: val dice')
ax.plot(v4['epochs'][mask_v4], v4['val_dice'][mask_v4], color='#2ecc71', alpha=0.7, linewidth=2, label='V4: val dice')

if mask_old.sum() > 5:
    ax.plot(old['epochs'][mask_old], ema(old['val_dice'][mask_old]), color='#e74c3c', linewidth=2.5, ls='--', label='Old: EMA')
if mask_v4.sum() > 5:
    ax.plot(v4['epochs'][mask_v4], ema(v4['val_dice'][mask_v4]), color='#2ecc71', linewidth=2.5, ls='--', label='V4: EMA')

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Pseudo Dice', fontsize=12)
ax.set_title('Validation Dice (First 100 Epochs - Zoomed)', fontsize=14)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim([0, 0.35])
ax.grid(True, alpha=0.3)

# --- Plot 3: Train + Val Loss ---
ax = axes[1, 0]
ax.plot(old['epochs'], old['val_loss'], color='#e74c3c', alpha=0.4, linewidth=1, label='Old: val loss')
ax.plot(v4['epochs'], v4['val_loss'], color='#2ecc71', alpha=0.6, linewidth=1.5, label='V4: val loss')
if len(old['val_loss']) > 5:
    ax.plot(old['epochs'], ema(old['val_loss']), color='#e74c3c', linewidth=2.5, ls='--', label='Old: val loss (EMA)')
if len(v4['val_loss']) > 5:
    ax.plot(v4['epochs'], ema(v4['val_loss']), color='#2ecc71', linewidth=2.5, ls='--', label='V4: val loss (EMA)')

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Loss', fontsize=12)
ax.set_title('Validation Loss', fontsize=14)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)

# --- Plot 4: Learning Rate ---
ax = axes[1, 1]
ax.plot(old['epochs'], old['lr'], color='#e74c3c', linewidth=2, label='Old: PolyLR (SGD, lr=0.01)')
ax.plot(v4['epochs'], v4['lr'], color='#2ecc71', linewidth=2, label='V4: CosineAnnealing (AdamW, lr=3e-4)')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Learning Rate', fontsize=12)
ax.set_title('Learning Rate Schedule', fontsize=14)
ax.legend(loc='upper right', fontsize=10)
ax.set_yscale('log')
ax.grid(True, alpha=0.3)

# Add text box with key differences
textstr = '\n'.join([
    'Key Differences:',
    f'Old: SGD(lr=0.01) + PolyLR, patch [96,192,192], batch 2',
    f'     441 epochs, early stopped, best dice ≈ 0.26',
    f'V4:  AdamW(lr=3e-4) + CosineAnnealing, patch [128,256,256], batch 4',
    f'     epoch {v4["epochs"][-1]}, current dice ≈ {v4["val_dice"][-1]:.3f}, still climbing',
    f'     clDice warmup 30→80, stronger augmentation',
])
fig.text(0.5, 0.01, textstr, fontsize=11, fontfamily='monospace',
         ha='center', va='bottom',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout(rect=[0, 0.08, 1, 0.96])
out_path = f"{args.data}/training_comparison.png"
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nSaved to: {out_path}")
plt.close()
