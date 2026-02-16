#!/usr/bin/env python3
"""
Post-processing pipeline for brain vessel segmentation predictions.

Vessels are extremely sparse (~0.5% of voxels). Even small false-positive 
clusters tank Dice score. This pipeline applies:

1. Small component removal - removes isolated noise clusters
2. Optional hole filling - fills small gaps in vessel continuity
3. Optional threshold tuning - if working with probability maps

Usage:
    # Post-process a directory of predictions
    python postprocess_vessels.py --input_dir /path/to/predictions --output_dir /path/to/postprocessed
    
    # With custom minimum component size
    python postprocess_vessels.py --input_dir /path/to/predictions --output_dir /path/to/postprocessed --min_size 50

    # Evaluate different thresholds against GT labels
    python postprocess_vessels.py --input_dir /path/to/predictions --gt_dir /path/to/gt --sweep
"""

import argparse
import os
import glob
import numpy as np
import nibabel as nib
from scipy import ndimage
from typing import Tuple, Optional
from concurrent.futures import ProcessPoolExecutor
import json


def remove_small_components(mask: np.ndarray, min_size: int = 20) -> np.ndarray:
    """Remove connected components smaller than min_size voxels.
    
    This is critical for vessel segmentation because:
    - Vessels are thin, elongated structures → true vessel clusters are always connected
    - Small isolated clusters are almost always false positives (noise)
    - Removing them dramatically improves precision without hurting recall much
    
    Args:
        mask: Binary segmentation mask (0/1)
        min_size: Minimum component size in voxels to keep
        
    Returns:
        Cleaned binary mask
    """
    if np.sum(mask) == 0:
        return mask
    
    # 26-connectivity (3D) to connect diagonal-touching voxels  
    structure = ndimage.generate_binary_structure(3, 3)
    labeled, num_features = ndimage.label(mask, structure=structure)
    
    if num_features == 0:
        return mask
    
    # Count size of each component
    component_sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
    
    # Keep only components >= min_size
    keep_mask = np.zeros_like(mask)
    for i, size in enumerate(component_sizes):
        if size >= min_size:
            keep_mask[labeled == (i + 1)] = 1
    
    removed_voxels = int(np.sum(mask) - np.sum(keep_mask))
    removed_components = int(np.sum(component_sizes < min_size))
    
    return keep_mask


def fill_small_holes(mask: np.ndarray, max_hole_size: int = 10) -> np.ndarray:
    """Fill small holes in vessel segmentation to improve continuity.
    
    Small gaps (1-10 voxels) in vessel centerlines are common artifacts
    from thresholding. Filling them helps connectivity without adding
    significant false positives.
    
    Args:
        mask: Binary segmentation mask
        max_hole_size: Maximum hole size (voxels) to fill
        
    Returns:
        Mask with small holes filled
    """
    if np.sum(mask) == 0:
        return mask
    
    # Invert mask to find holes
    inverted = 1 - mask
    structure = ndimage.generate_binary_structure(3, 3)
    labeled_holes, num_holes = ndimage.label(inverted, structure=structure)
    
    filled = mask.copy()
    for i in range(1, num_holes + 1):
        hole = (labeled_holes == i)
        hole_size = np.sum(hole)
        if hole_size <= max_hole_size:
            filled[hole] = 1
    
    return filled


def compute_dice(pred: np.ndarray, gt: np.ndarray, smooth: float = 1e-8) -> float:
    """Compute Dice score between binary masks."""
    intersection = np.sum(pred * gt)
    return (2.0 * intersection + smooth) / (np.sum(pred) + np.sum(gt) + smooth)


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Compute comprehensive segmentation metrics."""
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))
    
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    return {
        'dice': float(dice),
        'precision': float(precision),
        'recall': float(recall),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'pred_volume': int(np.sum(pred)),
        'gt_volume': int(np.sum(gt)),
    }


def postprocess_single(args_tuple):
    """Process a single file (for parallel execution)."""
    input_path, output_path, min_size, fill_holes, max_hole_size = args_tuple
    
    img = nib.load(input_path)
    data = img.get_fdata().astype(np.uint8)
    
    # Step 1: Remove small connected components
    cleaned = remove_small_components(data, min_size=min_size)
    
    # Step 2: Optional hole filling
    if fill_holes:
        cleaned = fill_small_holes(cleaned, max_hole_size=max_hole_size)
    
    # Save
    out_img = nib.Nifti1Image(cleaned.astype(np.uint8), img.affine, img.header)
    nib.save(out_img, output_path)
    
    name = os.path.basename(input_path)
    orig_vol = int(np.sum(data))
    new_vol = int(np.sum(cleaned))
    removed = orig_vol - new_vol
    
    return name, orig_vol, new_vol, removed


def sweep_min_sizes(pred_dir: str, gt_dir: str, min_sizes: list = None):
    """Find optimal min_size by sweeping values against ground truth.
    
    Args:
        pred_dir: Directory with binary predictions
        gt_dir: Directory with ground truth labels
        min_sizes: List of min_size values to try
    """
    if min_sizes is None:
        min_sizes = [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500]
    
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.nii.gz")))
    
    print(f"Sweeping {len(min_sizes)} min_size values on {len(pred_files)} predictions")
    print(f"{'min_size':>10} | {'Dice':>8} | {'Precision':>10} | {'Recall':>8} | {'Removed%':>10}")
    print("-" * 60)
    
    best_dice = 0
    best_size = 0
    results = {}
    
    for min_size in min_sizes:
        all_metrics = []
        total_removed = 0
        total_orig = 0
        
        for pred_path in pred_files:
            name = os.path.basename(pred_path)
            gt_path = os.path.join(gt_dir, name)
            
            if not os.path.exists(gt_path):
                continue
            
            pred = nib.load(pred_path).get_fdata().astype(np.uint8)
            gt = nib.load(gt_path).get_fdata().astype(np.uint8)
            
            orig_vol = np.sum(pred)
            cleaned = remove_small_components(pred, min_size=min_size) if min_size > 0 else pred
            new_vol = np.sum(cleaned)
            
            total_orig += orig_vol
            total_removed += (orig_vol - new_vol)
            
            metrics = compute_metrics(cleaned, gt)
            all_metrics.append(metrics)
        
        if not all_metrics:
            print(f"No matching GT files found in {gt_dir}")
            return
        
        mean_dice = np.mean([m['dice'] for m in all_metrics])
        mean_prec = np.mean([m['precision'] for m in all_metrics])
        mean_rec = np.mean([m['recall'] for m in all_metrics])
        pct_removed = (total_removed / max(total_orig, 1)) * 100
        
        print(f"{min_size:>10} | {mean_dice:>8.4f} | {mean_prec:>10.4f} | {mean_rec:>8.4f} | {pct_removed:>9.1f}%")
        
        results[min_size] = {
            'dice': float(mean_dice),
            'precision': float(mean_prec),
            'recall': float(mean_rec),
            'pct_removed': float(pct_removed),
        }
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_size = min_size
    
    print(f"\n✓ Best min_size={best_size} → Dice={best_dice:.4f}")
    return results, best_size


def main():
    parser = argparse.ArgumentParser(description="Post-process vessel segmentation predictions")
    parser.add_argument("--input_dir", required=True, help="Directory with prediction .nii.gz files")
    parser.add_argument("--output_dir", default=None, help="Output directory (default: input_dir + '_postprocessed')")
    parser.add_argument("--gt_dir", default=None, help="Ground truth directory for evaluation")
    parser.add_argument("--min_size", type=int, default=20, help="Minimum connected component size to keep (voxels)")
    parser.add_argument("--fill_holes", action="store_true", help="Fill small holes in vessels")
    parser.add_argument("--max_hole_size", type=int, default=10, help="Maximum hole size to fill")
    parser.add_argument("--sweep", action="store_true", help="Sweep min_size values to find optimal")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    # Sweep mode
    if args.sweep:
        if args.gt_dir is None:
            print("ERROR: --gt_dir required for sweep mode")
            return
        results, best = sweep_min_sizes(args.input_dir, args.gt_dir)
        return
    
    # Standard post-processing mode
    output_dir = args.output_dir or (args.input_dir.rstrip('/') + '_postprocessed')
    os.makedirs(output_dir, exist_ok=True)
    
    input_files = sorted(glob.glob(os.path.join(args.input_dir, "*.nii.gz")))
    print(f"Post-processing {len(input_files)} files → {output_dir}")
    print(f"  min_size={args.min_size}, fill_holes={args.fill_holes}, max_hole_size={args.max_hole_size}")
    
    # Prepare arguments for parallel processing
    tasks = []
    for f in input_files:
        out_path = os.path.join(output_dir, os.path.basename(f))
        tasks.append((f, out_path, args.min_size, args.fill_holes, args.max_hole_size))
    
    # Process in parallel
    total_orig = 0
    total_new = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for name, orig, new, removed in executor.map(postprocess_single, tasks):
            total_orig += orig
            total_new += new
            if removed > 0:
                print(f"  {name}: {orig} → {new} voxels (removed {removed})")
    
    pct = (total_orig - total_new) / max(total_orig, 1) * 100
    print(f"\nTotal: {total_orig} → {total_new} voxels ({pct:.1f}% removed)")
    
    # Evaluate against GT if provided
    if args.gt_dir:
        print(f"\n=== Evaluation against GT ===")
        out_files = sorted(glob.glob(os.path.join(output_dir, "*.nii.gz")))
        
        all_metrics_before = []
        all_metrics_after = []
        
        for out_path in out_files:
            name = os.path.basename(out_path)
            gt_path = os.path.join(args.gt_dir, name)
            pred_path = os.path.join(args.input_dir, name)
            
            if not os.path.exists(gt_path):
                continue
            
            gt = nib.load(gt_path).get_fdata().astype(np.uint8)
            pred = nib.load(pred_path).get_fdata().astype(np.uint8)
            post = nib.load(out_path).get_fdata().astype(np.uint8)
            
            m_before = compute_metrics(pred, gt)
            m_after = compute_metrics(post, gt)
            all_metrics_before.append(m_before)
            all_metrics_after.append(m_after)
        
        if all_metrics_before:
            dice_before = np.mean([m['dice'] for m in all_metrics_before])
            dice_after = np.mean([m['dice'] for m in all_metrics_after])
            prec_before = np.mean([m['precision'] for m in all_metrics_before])
            prec_after = np.mean([m['precision'] for m in all_metrics_after])
            rec_before = np.mean([m['recall'] for m in all_metrics_before])
            rec_after = np.mean([m['recall'] for m in all_metrics_after])
            
            print(f"{'Metric':<12} | {'Before':>8} | {'After':>8} | {'Delta':>8}")
            print("-" * 45)
            print(f"{'Dice':<12} | {dice_before:>8.4f} | {dice_after:>8.4f} | {dice_after-dice_before:>+8.4f}")
            print(f"{'Precision':<12} | {prec_before:>8.4f} | {prec_after:>8.4f} | {prec_after-prec_before:>+8.4f}")
            print(f"{'Recall':<12} | {rec_before:>8.4f} | {rec_after:>8.4f} | {rec_after-rec_before:>+8.4f}")


if __name__ == '__main__':
    main()
