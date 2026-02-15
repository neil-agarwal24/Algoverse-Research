#!/usr/bin/env python3
"""
Intensity standardization (histogram standardization) for MRA images.
Uses torchio.HistogramStandardization exactly like COSTA does.
Uses pre-computed landmarks from COSTA dataset.
"""

import os
import sys
import glob
from pathlib import Path
import argparse

import torchio
import SimpleITK as sitk
import torch
import tqdm

# Configuration
INPUT_DIR = Path("/home/ubuntu/COSTA/costa_inference/skull_stripped")
OUTPUT_DIR = Path("/home/ubuntu/COSTA/costa_inference/standardized")
LANDMARKS_PATH = "/home/ubuntu/COSTA_model/costa/preprocessing/hist_standardization/landmarks.pth"


def perform_histogram_standardization(in_folder, landmarks_dict, out_folder, skip_existing=True):
    """
    Perform histogram standardization using torchio.
    This is the exact same method used by COSTA.
    """
    files = sorted(glob.glob(os.path.join(in_folder, "*.nii.gz")))
    
    if skip_existing:
        existing = set(os.path.basename(f) for f in glob.glob(os.path.join(out_folder, "*.nii.gz")))
        files = [f for f in files if os.path.basename(f) not in existing]
    
    if not files:
        print("No files to process (all already exist)", flush=True)
        return 0, 0
    
    print(f"Processing {len(files)} files...", flush=True)
    
    # Create the transform with landmarks - masking_method=lambda x: x > 0 for skull-stripped images
    transform = torchio.HistogramStandardization(landmarks_dict, masking_method=lambda x: x > 0)
    
    success = 0
    failed = []
    
    for file in tqdm.tqdm(files, desc="Standardizing"):
        try:
            # Load as torchio Subject
            subject = torchio.Subject(
                image=torchio.ScalarImage(file)
            )
            
            # Apply transform
            transformed = transform(subject)
            
            # Save using SimpleITK (like COSTA does)
            transformed_image = transformed['image'].as_sitk()
            output_path = os.path.join(out_folder, os.path.basename(file))
            sitk.WriteImage(transformed_image, output_path)
            
            success += 1
            
        except Exception as e:
            failed.append((os.path.basename(file), str(e)))
            print(f"\nError processing {os.path.basename(file)}: {e}", flush=True)
    
    return success, failed


def main():
    parser = argparse.ArgumentParser(description="Histogram standardization for MRA images (using torchio)")
    parser.add_argument("--input_dir", type=str, default=str(INPUT_DIR),
                        help="Directory containing skull-stripped MRA images")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR),
                        help="Output directory for standardized images")
    parser.add_argument("--landmarks", type=str, default=LANDMARKS_PATH,
                        help="Path to landmarks.pth file")
    parser.add_argument("--no-skip", action="store_true",
                        help="Don't skip existing files, reprocess everything")
    args = parser.parse_args()
    
    print("=" * 50, flush=True)
    print("INTENSITY STANDARDIZATION (torchio)", flush=True)
    print("=" * 50, flush=True)
    print(flush=True)
    
    # Validate inputs
    if not os.path.exists(args.input_dir):
        print(f"ERROR: Input directory not found: {args.input_dir}", flush=True)
        sys.exit(1)
    
    if not os.path.exists(args.landmarks):
        print(f"ERROR: Landmarks file not found: {args.landmarks}", flush=True)
        sys.exit(1)
    
    # Load landmarks (use weights_only=False for PyTorch 2.6+ compatibility)
    print(f"Loading landmarks from: {args.landmarks}", flush=True)
    landmarks_data = torch.load(args.landmarks, map_location='cpu', weights_only=False)
    
    # Ensure landmarks_dict is in the correct format for torchio
    # torchio.HistogramStandardization expects {key: landmarks_array}
    if isinstance(landmarks_data, dict) and 'image' in landmarks_data:
        landmarks_dict = landmarks_data
        lm_values = landmarks_dict['image']
        print(f"  Landmarks: {len(lm_values)} values", flush=True)
        print(f"  Range: [{min(lm_values):.2f}, {max(lm_values):.2f}]", flush=True)
    else:
        # Wrap raw tensor/array in dict with 'image' key to match Subject image key
        print(f"  Raw landmarks detected (type: {type(landmarks_data).__name__}), wrapping in dict...", flush=True)
        if hasattr(landmarks_data, 'numpy'):
            landmarks_data = landmarks_data.numpy()
        landmarks_dict = {'image': landmarks_data}
        print(f"  Landmarks: {len(landmarks_data)} values", flush=True)
        print(f"  Range: [{min(landmarks_data):.2f}, {max(landmarks_data):.2f}]", flush=True)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Get counts
    input_files = glob.glob(os.path.join(args.input_dir, "*.nii.gz"))
    existing_files = glob.glob(os.path.join(args.output_dir, "*.nii.gz"))
    
    print(f"\nInput files: {len(input_files)}", flush=True)
    print(f"Already processed: {len(existing_files)}", flush=True)
    print(f"To process: {len(input_files) - len(existing_files)}", flush=True)
    print(flush=True)
    
    if len(input_files) == len(existing_files) and not args.no_skip:
        print("[OK] All files already processed!", flush=True)
        return
    
    print("=" * 50, flush=True)
    
    # Perform standardization
    success, failed = perform_histogram_standardization(
        in_folder=args.input_dir,
        landmarks_dict=landmarks_dict,
        out_folder=args.output_dir,
        skip_existing=not args.no_skip
    )
    
    print("=" * 50, flush=True)
    
    # Report failures
    if failed:
        print(f"\n⚠ {len(failed)} files failed:", flush=True)
        for fname, error in failed[:20]:
            print(f"  - {fname}: {error}", flush=True)
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more", flush=True)
    
    # Final summary
    print(flush=True)
    print("=" * 50, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 50, flush=True)
    final_count = len(glob.glob(os.path.join(args.output_dir, "*.nii.gz")))
    print(f"Total output files: {final_count}", flush=True)
    print(f"Expected: {len(input_files)}", flush=True)
    
    if final_count == len(input_files):
        print("\n[OK] All files processed successfully!", flush=True)
    else:
        print(f"\n⚠ Warning: {len(input_files) - final_count} files may have failed", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
