#!/usr/bin/env python3
"""
Quick validation test: load checkpoint, predict on a few val subjects,
compute dice before/after post-processing.

This runs separately from training and doesn't interfere with it.
"""

import torch
import numpy as np
import nibabel as nib
import json
import os
import sys
import blosc2
from scipy import ndimage

# ---- Config ----
FOLD_DIR = "/home/ubuntu/COSTA-NEW/nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerCLDicePseudoDice__nnUNetResEncUNetPlans__3d_fullres/fold_0"
PREPROC_DIR = "/home/ubuntu/COSTA-NEW/nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetPlans_3d_fullres"
GT_DIR = "/home/ubuntu/COSTA-NEW/nnUNet_preprocessed/Dataset003_BrainVessels568/gt_segmentations"
SPLITS_FILE = "/home/ubuntu/COSTA-NEW/nnUNet_preprocessed/Dataset003_BrainVessels568/splits_final.json"
PLANS_FILE = "/home/ubuntu/COSTA-NEW/nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetResEncUNetPlans.json"

N_SUBJECTS = 5  # Quick test on 5 subjects
PATCH_SIZE = [128, 256, 256]
STEP_SIZE = 0.5

def load_b2nd(path):
    """Load preprocessed data from blosc2 format."""
    arr = blosc2.open(path)
    return np.array(arr)

def remove_small_components(mask, min_size=20):
    """Remove connected components smaller than min_size."""
    if np.sum(mask) == 0:
        return mask
    structure = ndimage.generate_binary_structure(3, 3)
    labeled, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    keep = np.zeros_like(mask)
    for i, s in enumerate(sizes):
        if s >= min_size:
            keep[labeled == (i + 1)] = 1
    return keep

def compute_dice(pred, gt):
    """Compute Dice score."""
    intersection = np.sum(pred * gt)
    return (2.0 * intersection + 1e-8) / (np.sum(pred) + np.sum(gt) + 1e-8)

def sliding_window_predict(model, data, patch_size, step_size, device):
    """Simple sliding window prediction."""
    model.eval()
    
    C, D, H, W = data.shape
    pD, pH, pW = patch_size
    
    # Compute steps
    steps_d = compute_steps(D, pD, step_size)
    steps_h = compute_steps(H, pH, step_size)
    steps_w = compute_steps(W, pW, step_size)
    
    # Accumulate predictions
    pred_sum = np.zeros((2, D, H, W), dtype=np.float32)
    count = np.zeros((D, H, W), dtype=np.float32)
    
    # Gaussian importance weighting
    gauss = _get_gaussian(patch_size)
    
    total_patches = len(steps_d) * len(steps_h) * len(steps_w)
    done = 0
    
    with torch.no_grad():
        for d in steps_d:
            for h in steps_h:
                for w in steps_w:
                    patch = data[:, d:d+pD, h:h+pH, w:w+pW]
                    
                    # Pad if needed
                    actual_shape = patch.shape[1:]
                    if actual_shape != tuple(patch_size):
                        padded = np.zeros((C, pD, pH, pW), dtype=np.float32)
                        padded[:, :actual_shape[0], :actual_shape[1], :actual_shape[2]] = patch
                        patch = padded
                    
                    # Run through model
                    patch_tensor = torch.from_numpy(patch[None]).to(device, dtype=torch.float32)
                    
                    with torch.amp.autocast('cuda'):
                        output = model(patch_tensor)
                    
                    # Handle deep supervision (take first/highest res output)
                    if isinstance(output, (list, tuple)):
                        output = output[0]
                    
                    pred_patch = torch.softmax(output, dim=1)[0].cpu().numpy()
                    
                    # Accumulate with Gaussian weighting
                    sD = min(pD, D - d)
                    sH = min(pH, H - h)
                    sW = min(pW, W - w)
                    
                    pred_sum[:, d:d+sD, h:h+sH, w:w+sW] += pred_patch[:, :sD, :sH, :sW] * gauss[:sD, :sH, :sW]
                    count[d:d+sD, h:h+sH, w:w+sW] += gauss[:sD, :sH, :sW]
                    
                    done += 1
    
    # Average
    count = np.maximum(count, 1e-8)
    pred_sum /= count[None]
    
    return pred_sum

def compute_steps(image_size, patch_size, step_size):
    """Compute sliding window step positions."""
    if image_size <= patch_size:
        return [0]
    step = max(1, int(patch_size * step_size))
    steps = list(range(0, image_size - patch_size + 1, step))
    if steps[-1] + patch_size < image_size:
        steps.append(image_size - patch_size)
    return steps

def _get_gaussian(patch_size, sigma_scale=1./8):
    """Create Gaussian importance map for sliding window."""
    tmp = np.zeros(patch_size)
    center = [i // 2 for i in patch_size]
    sigmas = [i * sigma_scale for i in patch_size]
    tmp[tuple(center)] = 1
    gaussian = ndimage.gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)
    gaussian = gaussian / gaussian.max()
    gaussian[gaussian < 1e-7] = 1e-7
    return gaussian.astype(np.float32)


def main():
    print("=" * 60)
    print("QUICK VALIDATION TEST WITH POST-PROCESSING")
    print("=" * 60)
    
    # Load splits
    with open(SPLITS_FILE) as f:
        splits = json.load(f)
    val_keys = splits[0]['val'][:N_SUBJECTS]
    
    # Load checkpoint 
    ckpt_path = os.path.join(FOLD_DIR, "checkpoint_best.pth")
    print(f"\nLoading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    # Build model from plans
    with open(PLANS_FILE) as f:
        plans = json.load(f)
    
    config = plans['configurations']['3d_fullres']
    arch_kwargs = config['architecture']['arch_kwargs']
    
    # Import and build architecture
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    
    # Resolve string references to actual classes
    import torch.nn as nn
    conv_op = nn.Conv3d
    norm_op = nn.InstanceNorm3d
    nonlin = nn.LeakyReLU
    
    model = ResidualEncoderUNet(
        input_channels=2,  # T1 + T2
        n_stages=arch_kwargs['n_stages'],
        features_per_stage=arch_kwargs['features_per_stage'],
        conv_op=conv_op,
        kernel_sizes=arch_kwargs['kernel_sizes'],
        strides=arch_kwargs['strides'],
        n_blocks_per_stage=arch_kwargs['n_blocks_per_stage'],
        num_classes=2,
        n_conv_per_stage_decoder=arch_kwargs['n_conv_per_stage_decoder'],
        conv_bias=arch_kwargs['conv_bias'],
        norm_op=norm_op,
        norm_op_kwargs=arch_kwargs['norm_op_kwargs'],
        dropout_op=None,
        nonlin=nonlin,
        nonlin_kwargs=arch_kwargs['nonlin_kwargs'],
        deep_supervision=True,
    )
    
    # Load weights
    model.load_state_dict(checkpoint['network_weights'])
    device = torch.device('cuda:0')
    model = model.to(device)
    model.eval()
    print(f"Model loaded successfully")
    
    # Process each validation subject
    results = []
    min_sizes_to_test = [0, 10, 20, 50, 100]
    
    for i, key in enumerate(val_keys):
        print(f"\n--- [{i+1}/{len(val_keys)}] {key} ---")
        
        # Load preprocessed data
        data_path = os.path.join(PREPROC_DIR, f"{key}.b2nd")
        data = load_b2nd(data_path).astype(np.float32)
        print(f"  Data shape: {data.shape}")
        
        # Run sliding window prediction
        print(f"  Running inference (patch={PATCH_SIZE}, step={STEP_SIZE})...")
        pred_probs = sliding_window_predict(model, data, PATCH_SIZE, STEP_SIZE, device)
        
        # Binary prediction (argmax)
        pred_binary = (pred_probs[1] > 0.5).astype(np.uint8)
        
        # Load GT
        gt_path = os.path.join(GT_DIR, f"{key}.nii.gz")
        gt = nib.load(gt_path).get_fdata().astype(np.uint8)
        # GT nifti loads as (W, H, D) but preprocessed data is (D, H, W) — transpose
        if gt.shape != pred_binary.shape and tuple(reversed(gt.shape)) == pred_binary.shape:
            gt = np.transpose(gt, (2, 1, 0))
        elif gt.shape != pred_binary.shape and gt.shape[0] == pred_binary.shape[-1]:
            gt = np.transpose(gt, (2, 1, 0))
        print(f"  GT shape (aligned): {gt.shape}, vessel fraction: {np.mean(gt > 0)*100:.2f}%")
        
        # Handle shape mismatch (preprocessed may differ from GT)
        if pred_binary.shape != gt.shape:
            print(f"  Shape mismatch: pred={pred_binary.shape}, gt={gt.shape}, cropping to min")
            min_shape = tuple(min(p, g) for p, g in zip(pred_binary.shape, gt.shape))
            pred_binary = pred_binary[:min_shape[0], :min_shape[1], :min_shape[2]]
            gt = gt[:min_shape[0], :min_shape[1], :min_shape[2]]
        
        pred_volume = np.sum(pred_binary)
        gt_volume = np.sum(gt)
        
        # Test different post-processing thresholds
        subject_results = {'key': key}
        for min_size in min_sizes_to_test:
            if min_size == 0:
                cleaned = pred_binary
            else:
                cleaned = remove_small_components(pred_binary, min_size=min_size)
            
            dice = compute_dice(cleaned, gt)
            removed = pred_volume - np.sum(cleaned)
            subject_results[f'dice_ms{min_size}'] = dice
            subject_results[f'removed_ms{min_size}'] = int(removed)
        
        results.append(subject_results)
        
        # Print this subject's results
        raw_dice = subject_results['dice_ms0']
        best_dice = max(subject_results[f'dice_ms{ms}'] for ms in min_sizes_to_test)
        best_ms = max(min_sizes_to_test, key=lambda ms: subject_results[f'dice_ms{ms}'])
        print(f"  Pred volume: {pred_volume}, GT volume: {gt_volume}")
        print(f"  Raw dice: {raw_dice:.4f}, Best dice: {best_dice:.4f} (min_size={best_ms})")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY ({len(results)} subjects)")
    print(f"{'='*70}")
    print(f"{'min_size':>10} | {'Mean Dice':>10} | {'Std':>8} | {'Mean Removed':>14}")
    print("-" * 50)
    
    for min_size in min_sizes_to_test:
        dices = [r[f'dice_ms{min_size}'] for r in results]
        removed = [r[f'removed_ms{min_size}'] for r in results]
        print(f"{min_size:>10} | {np.mean(dices):>10.4f} | {np.std(dices):>8.4f} | {np.mean(removed):>14.0f}")
    
    print(f"\nDelta (best post-proc vs raw):")
    raw_mean = np.mean([r['dice_ms0'] for r in results])
    best_ms = max(min_sizes_to_test, key=lambda ms: np.mean([r[f'dice_ms{ms}'] for r in results]))
    best_mean = np.mean([r[f'dice_ms{best_ms}'] for r in results])
    print(f"  Raw: {raw_mean:.4f} → Post-processed (min_size={best_ms}): {best_mean:.4f} = +{best_mean-raw_mean:.4f}")


if __name__ == '__main__':
    main()
