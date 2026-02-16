#!/usr/bin/env python3
"""Plot comparison of ALL training runs overlayed."""

import re
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
import os

def parse_log(log_path):
    """Parse training log to extract epoch metrics."""
    epochs = []
    train_losses = []
    val_losses = []
    train_dices = []
    val_dices = []
    ema_dices = []
    lrs = []
    epoch_times = []
    
    current_epoch = None
    current_lr = None
    tl = vl = td = vd = None
    
    with open(log_path, 'r') as f:
        for line in f:
            # Parse epoch number
            m = re.search(r'Epoch (\d+)\s*$', line)
            if m:
                current_epoch = int(m.group(1))
                if current_epoch >= 1000:
                    current_epoch = None
                continue
            
            if current_epoch is None:
                continue
            
            m = re.search(r'Current learning rate:\s*([\d.e\-]+)', line)
            if m:
                current_lr = float(m.group(1))
                continue
            
            m = re.search(r'train_loss:\s*([\d.e\-]+)', line)
            if m:
                tl = float(m.group(1))
                continue
            
            m = re.search(r'val_loss:\s*([\d.e\-]+)', line)
            if m:
                vl = float(m.group(1))
                continue
            
            m = re.search(r'train_pseudo_dice:\s*([\d.]+)', line)
            if m:
                td = float(m.group(1))
                continue
            
            m = re.search(r'val_pseudo_dice:\s*([\d.]+)', line)
            if m:
                vd = float(m.group(1))
                epochs.append(current_epoch)
                train_losses.append(tl if tl else 0)
                val_losses.append(vl if vl else 0)
                train_dices.append(td if td else 0)
                val_dices.append(vd)
                lrs.append(current_lr if current_lr else 0)
                current_epoch = None
                continue
            
            # Also try to catch EMA dice
            m = re.search(r'New best EMA pseudo Dice:\s*([\d.]+)', line)
            if m:
                ema_dices.append(float(m.group(1)))
                continue
            
            m = re.search(r'Epoch time:\s*([\d.]+)', line)
            if m:
                epoch_times.append(float(m.group(1)))
                continue
    
    return {
        'epochs': np.array(epochs),
        'train_loss': np.array(train_losses),
        'val_loss': np.array(val_losses), 
        'train_dice': np.array(train_dices),
        'val_dice': np.array(val_dices),
        'lr': np.array(lrs),
        'epoch_times': np.array(epoch_times),
        'best_ema': max(ema_dices) if ema_dices else 0,
    }


def ema(data, alpha=0.1):
    result = np.zeros_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
    return result


base = "/home/ubuntu/COSTA-NEW/nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerCLDicePseudoDice__nnUNetResEncUNetPlans__3d_fullres"

# Define runs
runs = {}

# Old run (v1 — SGD + PolyLR, patch 96x192x192, batch 2)
log_old = f"{base}/fold_0_old_dice026/training_log_2026_2_3_06_27_32.txt"
if os.path.exists(log_old):
    runs['V1 (SGD+PolyLR, patch 96³)'] = {
        'data': parse_log(log_old),
        'color': '#e74c3c',  # red
        'ls': '-',
        'alpha': 0.3,
    }

# V4 run (AdamW + Cosine, patch 128x256x256, batch 4, clDice warmup, fp16)
log_v4 = f"{base}/fold_0_v4_backup/training_log_2026_2_15_19_59_23.txt"
if os.path.exists(log_v4):
    runs['V4 (AdamW+Cosine, clDice, fp16)'] = {
        'data': parse_log(log_v4),
        'color': '#3498db',  # blue
        'ls': '-',
        'alpha': 0.5,
    }

# V5 run (current — torch.compile, bf16, optimized DL, no clDice)
log_v5 = f"{base}/fold_0/training_log_2026_2_16_08_32_01.txt"
if os.path.exists(log_v5):
    runs['V5 (torch.compile, bf16, no clDice)'] = {
        'data': parse_log(log_v5),
        'color': '#2ecc71',  # green
        'ls': '-',
        'alpha': 0.7,
    }

print("Runs found:")
for name, r in runs.items():
    d = r['data']
    n = len(d['epochs'])
    if n > 0:
        best = d['val_dice'].max()
        avg_time = d['epoch_times'].mean() if len(d['epoch_times']) > 0 else 0
        print(f"  {name}: {n} epochs (0-{d['epochs'][-1]}), best val dice={best:.4f}, best EMA={d['best_ema']:.4f}, avg epoch={avg_time:.1f}s")
    else:
        print(f"  {name}: NO DATA")

# ========== PLOT ==========
fig, axes = plt.subplots(2, 2, figsize=(22, 16))
fig.suptitle('Brain Vessel Segmentation — All Training Runs Comparison', 
             fontsize=18, fontweight='bold')

# --- Plot 1: Val Pseudo Dice (full) ---
ax = axes[0, 0]
for name, r in runs.items():
    d = r['data']
    if len(d['epochs']) == 0: continue
    ax.plot(d['epochs'], d['val_dice'], color=r['color'], alpha=r['alpha']*0.5, linewidth=0.8)
    if len(d['val_dice']) > 5:
        ax.plot(d['epochs'], ema(d['val_dice']), color=r['color'], linewidth=2.5, label=name)
    else:
        ax.plot(d['epochs'], d['val_dice'], color=r['color'], linewidth=2, label=name)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Pseudo Dice', fontsize=12)
ax.set_title('Validation Dice Score (EMA smoothed)', fontsize=14)
ax.legend(loc='lower right', fontsize=9)
ax.set_ylim([0, 0.45])
ax.grid(True, alpha=0.3)

# --- Plot 2: Train vs Val Dice (overfitting check) ---
ax = axes[0, 1]
for name, r in runs.items():
    d = r['data']
    if len(d['epochs']) == 0 or len(d['train_dice']) == 0: continue
    if d['train_dice'].max() > 0:
        gap = d['train_dice'] - d['val_dice']
        if len(gap) > 5:
            ax.plot(d['epochs'], ema(gap), color=r['color'], linewidth=2, label=f'{name}')
        else:
            ax.plot(d['epochs'], gap, color=r['color'], linewidth=2, label=f'{name}')

ax.axhline(y=0.1, color='red', linestyle='--', alpha=0.5, label='Overfit threshold')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Train Dice - Val Dice', fontsize=12)
ax.set_title('Generalization Gap (lower = better)', fontsize=14)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)

# --- Plot 3: Validation Loss ---
ax = axes[1, 0]
for name, r in runs.items():
    d = r['data']
    if len(d['epochs']) == 0: continue
    ax.plot(d['epochs'], d['val_loss'], color=r['color'], alpha=r['alpha']*0.5, linewidth=0.8)
    if len(d['val_loss']) > 5:
        ax.plot(d['epochs'], ema(d['val_loss']), color=r['color'], linewidth=2.5, label=name)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Loss', fontsize=12)
ax.set_title('Validation Loss', fontsize=14)
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)

# --- Plot 4: Learning Rate ---
ax = axes[1, 1]
for name, r in runs.items():
    d = r['data']
    if len(d['epochs']) == 0: continue
    ax.plot(d['epochs'], d['lr'], color=r['color'], linewidth=2, label=name)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Learning Rate', fontsize=12)
ax.set_title('Learning Rate Schedule', fontsize=14)
ax.legend(loc='upper right', fontsize=9)
ax.set_yscale('log')
ax.grid(True, alpha=0.3)

# Summary text box
lines = []
for name, r in runs.items():
    d = r['data']
    if len(d['epochs']) == 0: continue
    best_val = d['val_dice'].max()
    avg_t = d['epoch_times'].mean() if len(d['epoch_times']) > 0 else 0
    lines.append(f"{name}: {len(d['epochs'])} epochs, best val dice={best_val:.4f}, EMA={d['best_ema']:.4f}, avg={avg_t:.0f}s/epoch")

textstr = '\n'.join(lines)
fig.text(0.5, 0.01, textstr, fontsize=10, fontfamily='monospace',
         ha='center', va='bottom',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout(rect=[0, 0.06, 1, 0.96])
out_path = "/home/ubuntu/COSTA-NEW/training_all_runs.png"
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nSaved to: {out_path}")
plt.close()
