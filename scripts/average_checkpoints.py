#!/usr/bin/env python3
"""
Checkpoint averaging for nnUNet models.

Averages the weights of the best K checkpoints to produce a smoother, 
more generalizable model. This is a well-known technique from NLP/vision
that typically improves validation metrics by 0.5-2%.

For vessel segmentation with noisy pseudo-labels, this helps smooth out
checkpoint-specific overfitting to noise in the labels.

Usage:
    # Average best and latest checkpoints (default)
    python average_checkpoints.py --fold_dir /path/to/fold_0
    
    # Average with periodic checkpoints too
    python average_checkpoints.py --fold_dir /path/to/fold_0 --include_periodic
"""

import argparse
import os
import glob
import torch
import copy


def average_checkpoints(checkpoint_paths: list, output_path: str):
    """Average model weights from multiple checkpoints.
    
    Args:
        checkpoint_paths: List of paths to .pth checkpoint files
        output_path: Where to save the averaged checkpoint
    """
    if len(checkpoint_paths) == 0:
        print("ERROR: No checkpoints provided")
        return
    
    if len(checkpoint_paths) == 1:
        print("WARNING: Only 1 checkpoint found, copying directly")
        state = torch.load(checkpoint_paths[0], map_location='cpu')
        torch.save(state, output_path)
        return
    
    print(f"Averaging {len(checkpoint_paths)} checkpoints:")
    for p in checkpoint_paths:
        print(f"  - {os.path.basename(p)}")
    
    # Load first checkpoint as base
    avg_state = torch.load(checkpoint_paths[0], map_location='cpu')
    model_state = copy.deepcopy(avg_state['network_weights'])
    
    # Sum remaining checkpoint weights
    for path in checkpoint_paths[1:]:
        state = torch.load(path, map_location='cpu')
        for key in model_state:
            model_state[key] = model_state[key] + state['network_weights'][key]
    
    # Divide by number of checkpoints
    n = len(checkpoint_paths)
    for key in model_state:
        model_state[key] = model_state[key] / n
    
    # Save with averaged weights (keep other metadata from best checkpoint)
    avg_state['network_weights'] = model_state
    torch.save(avg_state, output_path)
    
    print(f"\n✓ Averaged checkpoint saved to: {output_path}")
    print(f"  Based on {n} checkpoints")


def main():
    parser = argparse.ArgumentParser(description="Average nnUNet checkpoint weights")
    parser.add_argument("--fold_dir", required=True, help="Path to fold directory (e.g., fold_0)")
    parser.add_argument("--output", default=None, help="Output path (default: fold_dir/checkpoint_averaged.pth)")
    parser.add_argument("--include_periodic", action="store_true", 
                        help="Include periodic checkpoints (checkpoint_*.pth)")
    
    args = parser.parse_args()
    
    fold_dir = args.fold_dir
    output_path = args.output or os.path.join(fold_dir, "checkpoint_averaged.pth")
    
    # Collect available checkpoints
    checkpoints = []
    
    # Always include best and latest
    best = os.path.join(fold_dir, "checkpoint_best.pth")
    latest = os.path.join(fold_dir, "checkpoint_latest.pth")
    final = os.path.join(fold_dir, "checkpoint_final.pth")
    
    for ckpt in [best, latest, final]:
        if os.path.exists(ckpt):
            checkpoints.append(ckpt)
    
    # Optionally include periodic checkpoints
    if args.include_periodic:
        periodic = sorted(glob.glob(os.path.join(fold_dir, "checkpoint_epoch_*.pth")))
        checkpoints.extend(periodic)
    
    # Deduplicate
    checkpoints = list(dict.fromkeys(checkpoints))
    
    if not checkpoints:
        print(f"ERROR: No checkpoints found in {fold_dir}")
        return
    
    average_checkpoints(checkpoints, output_path)


if __name__ == '__main__':
    main()
