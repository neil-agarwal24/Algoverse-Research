#!/usr/bin/env python3
"""
Complete inference and evaluation pipeline for vessel segmentation.

Steps:
1. Run nnUNet prediction with TTA (mirror augmentation) 
2. Apply post-processing (small component removal)
3. Evaluate against GT labels
4. Optionally average checkpoints first

Usage:
    # Full pipeline: predict + postprocess + evaluate
    python run_evaluation.py \
        --model_dir /home/ubuntu/COSTA-NEW/nnUNet_results/Dataset003_BrainVessels568/nnUNetTrainerCLDicePseudoDice__nnUNetResEncUNetPlans__3d_fullres \
        --input_dir /path/to/test_images \
        --gt_dir /path/to/test_labels \
        --output_dir /path/to/output

    # Prediction only (no GT available)
    python run_evaluation.py \
        --model_dir /home/ubuntu/COSTA-NEW/nnUNet_results/... \
        --input_dir /path/to/test_images \
        --output_dir /path/to/output

    # Evaluate existing predictions against GT
    python run_evaluation.py \
        --pred_dir /path/to/existing_predictions \
        --gt_dir /path/to/test_labels \
        --evaluate_only
"""

import argparse
import os
import sys
import json
import subprocess
import numpy as np
import nibabel as nib
import glob
from concurrent.futures import ProcessPoolExecutor

# Add scripts dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_vessels import remove_small_components, compute_metrics, sweep_min_sizes


def run_inference(model_dir: str, input_dir: str, output_dir: str, 
                  fold: int = 0, step_size: float = 0.5,
                  disable_tta: bool = False, checkpoint: str = "checkpoint_best.pth",
                  save_probabilities: bool = False):
    """Run nnUNet inference."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Build command
    cmd = [
        "nnUNetv2_predict",
        "-i", input_dir,
        "-o", output_dir,
        "-d", "003",
        "-p", "nnUNetResEncUNetPlans",
        "-tr", "nnUNetTrainerCLDicePseudoDice",
        "-c", "3d_fullres",
        "-f", str(fold),
        "-step_size", str(step_size),
        "-chk", checkpoint,
    ]
    
    if disable_tta:
        cmd.append("--disable_tta")
    
    if save_probabilities:
        cmd.append("--save_probabilities")
    
    print(f"\n{'='*60}")
    print(f"Running nnUNet inference")
    print(f"  Model: {model_dir}")
    print(f"  Input: {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  TTA: {'disabled' if disable_tta else 'enabled (mirror flips)'}")
    print(f"  Step size: {step_size}")
    print(f"  Checkpoint: {checkpoint}")
    print(f"{'='*60}\n")
    
    # Set environment 
    env = os.environ.copy()
    env["nnUNet_results"] = os.path.dirname(os.path.dirname(model_dir))
    
    result = subprocess.run(cmd, env=env, capture_output=False)
    
    if result.returncode != 0:
        print(f"ERROR: Inference failed with return code {result.returncode}")
        return False
    
    return True


def postprocess_predictions(pred_dir: str, output_dir: str, min_size: int = 20):
    """Apply post-processing to all predictions in a directory."""
    os.makedirs(output_dir, exist_ok=True)
    
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.nii.gz")))
    print(f"\nPost-processing {len(pred_files)} predictions (min_size={min_size})...")
    
    total_removed = 0
    total_orig = 0
    
    for pred_path in pred_files:
        img = nib.load(pred_path)
        data = img.get_fdata().astype(np.uint8)
        
        orig_vol = np.sum(data)
        cleaned = remove_small_components(data, min_size=min_size)
        new_vol = np.sum(cleaned)
        
        total_orig += orig_vol
        total_removed += (orig_vol - new_vol)
        
        out_path = os.path.join(output_dir, os.path.basename(pred_path))
        out_img = nib.Nifti1Image(cleaned.astype(np.uint8), img.affine, img.header)
        nib.save(out_img, out_path)
    
    pct = (total_removed / max(total_orig, 1)) * 100
    print(f"  Removed {total_removed} voxels ({pct:.1f}%)")
    
    return output_dir


def evaluate_predictions(pred_dir: str, gt_dir: str, label: str = ""):
    """Evaluate predictions against ground truth."""
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.nii.gz")))
    
    all_metrics = []
    per_subject = {}
    
    for pred_path in pred_files:
        name = os.path.basename(pred_path)
        gt_path = os.path.join(gt_dir, name)
        
        if not os.path.exists(gt_path):
            continue
        
        pred = nib.load(pred_path).get_fdata().astype(np.uint8)
        gt = nib.load(gt_path).get_fdata().astype(np.uint8)
        
        metrics = compute_metrics(pred, gt)
        all_metrics.append(metrics)
        per_subject[name] = metrics
    
    if not all_metrics:
        print(f"  WARNING: No matching GT files found")
        return None
    
    # Compute summary statistics
    dice_scores = [m['dice'] for m in all_metrics]
    prec_scores = [m['precision'] for m in all_metrics]
    rec_scores = [m['recall'] for m in all_metrics]
    
    summary = {
        'n_subjects': len(all_metrics),
        'dice_mean': float(np.mean(dice_scores)),
        'dice_std': float(np.std(dice_scores)),
        'dice_median': float(np.median(dice_scores)),
        'dice_min': float(np.min(dice_scores)),
        'dice_max': float(np.max(dice_scores)),
        'precision_mean': float(np.mean(prec_scores)),
        'recall_mean': float(np.mean(rec_scores)),
        'per_subject': per_subject,
    }
    
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}Evaluation Results (n={summary['n_subjects']}):")
    print(f"  Dice:      {summary['dice_mean']:.4f} ± {summary['dice_std']:.4f}  "
          f"(median={summary['dice_median']:.4f}, range=[{summary['dice_min']:.4f}, {summary['dice_max']:.4f}])")
    print(f"  Precision: {summary['precision_mean']:.4f}")
    print(f"  Recall:    {summary['recall_mean']:.4f}")
    
    # Show worst and best subjects
    sorted_by_dice = sorted(per_subject.items(), key=lambda x: x[1]['dice'])
    print(f"\n  Worst 5:")
    for name, m in sorted_by_dice[:5]:
        print(f"    {name}: dice={m['dice']:.4f}, prec={m['precision']:.4f}, rec={m['recall']:.4f}")
    print(f"  Best 5:")
    for name, m in sorted_by_dice[-5:]:
        print(f"    {name}: dice={m['dice']:.4f}, prec={m['precision']:.4f}, rec={m['recall']:.4f}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description="Vessel segmentation inference + evaluation pipeline")
    parser.add_argument("--model_dir", help="Path to trained model directory")
    parser.add_argument("--input_dir", help="Directory with test images (nnUNet format)")
    parser.add_argument("--output_dir", default="/tmp/vessel_eval", help="Output directory")
    parser.add_argument("--gt_dir", help="Ground truth label directory")
    parser.add_argument("--pred_dir", help="Existing predictions directory (skip inference)")
    parser.add_argument("--evaluate_only", action="store_true", help="Only evaluate existing predictions")
    parser.add_argument("--fold", type=int, default=0, help="Fold to use")
    parser.add_argument("--step_size", type=float, default=0.5, help="Sliding window step size (lower=more overlap=better)")
    parser.add_argument("--disable_tta", action="store_true", help="Disable test-time augmentation")
    parser.add_argument("--min_size", type=int, default=20, help="Min connected component size for post-processing")
    parser.add_argument("--sweep_postprocess", action="store_true", help="Sweep min_size values")
    parser.add_argument("--checkpoint", default="checkpoint_best.pth", help="Checkpoint to use")
    
    args = parser.parse_args()
    
    # Step 1: Run inference (unless evaluate_only or pred_dir provided)
    if args.evaluate_only and args.pred_dir:
        raw_pred_dir = args.pred_dir
    elif args.model_dir and args.input_dir:
        raw_pred_dir = os.path.join(args.output_dir, "raw_predictions")
        success = run_inference(
            model_dir=args.model_dir,
            input_dir=args.input_dir,
            output_dir=raw_pred_dir,
            fold=args.fold,
            step_size=args.step_size,
            disable_tta=args.disable_tta,
            checkpoint=args.checkpoint,
        )
        if not success:
            return
    else:
        parser.error("Provide either --model_dir + --input_dir, or --pred_dir + --evaluate_only")
        return
    
    # Step 2: Evaluate raw predictions
    if args.gt_dir:
        print(f"\n{'='*60}")
        print("EVALUATION: Raw predictions (no post-processing)")
        print(f"{'='*60}")
        raw_results = evaluate_predictions(raw_pred_dir, args.gt_dir, label="Raw")
        
        # Step 3: Sweep post-processing if requested
        if args.sweep_postprocess:
            print(f"\n{'='*60}")
            print("SWEEPING post-processing min_size values")
            print(f"{'='*60}")
            sweep_results, best_size = sweep_min_sizes(raw_pred_dir, args.gt_dir)
            args.min_size = best_size
        
        # Step 4: Apply post-processing and evaluate
        post_pred_dir = os.path.join(args.output_dir, "postprocessed")
        postprocess_predictions(raw_pred_dir, post_pred_dir, min_size=args.min_size)
        
        print(f"\n{'='*60}")
        print(f"EVALUATION: Post-processed (min_size={args.min_size})")
        print(f"{'='*60}")
        post_results = evaluate_predictions(post_pred_dir, args.gt_dir, label="Post-processed")
        
        # Save results
        results_path = os.path.join(args.output_dir, "evaluation_results.json")
        results = {
            'raw': raw_results,
            'postprocessed': post_results,
            'postprocess_min_size': args.min_size,
        }
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {results_path}")
    else:
        # Just post-process without evaluation
        post_pred_dir = os.path.join(args.output_dir, "postprocessed")
        postprocess_predictions(raw_pred_dir, post_pred_dir, min_size=args.min_size)
        print(f"\nPost-processed predictions saved to: {post_pred_dir}")


if __name__ == '__main__':
    main()
