#!/usr/bin/env python3
"""
Parallel skull stripping using HD-BET.
Splits subjects into batches and runs multiple HD-BET instances in parallel.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import re

# Configuration
INPUT_DIR = Path("/home/ubuntu/COSTA/costa_inference/input")
OUTPUT_DIR = Path("/home/ubuntu/COSTA/costa_inference/skull_stripped")
TEMP_DIR = Path("/home/ubuntu/COSTA/costa_inference/temp_batches")
NUM_WORKERS = 2  # Number of parallel HD-BET instances (2 x ~6.6GB = 13.2GB VRAM, safe for 24GB GPU)

def get_all_subjects():
    """Get list of all input files."""
    return sorted(INPUT_DIR.glob("*.nii.gz"))

def create_batch_dirs(files, num_batches):
    """Split files into batches and create temporary directories with symlinks."""
    batch_size = math.ceil(len(files) / num_batches)
    batch_dirs = []
    
    for i in range(num_batches):
        batch_files = files[i * batch_size : (i + 1) * batch_size]
        if not batch_files:
            continue
            
        batch_input = TEMP_DIR / f"batch_{i}" / "input"
        batch_output = TEMP_DIR / f"batch_{i}" / "output"
        batch_input.mkdir(parents=True, exist_ok=True)
        batch_output.mkdir(parents=True, exist_ok=True)
        
        # Create symlinks to input files
        for f in batch_files:
            link_path = batch_input / f.name
            if link_path.exists():
                link_path.unlink()
            link_path.symlink_to(f.resolve())
        
        batch_dirs.append((i, batch_input, batch_output, len(batch_files)))
    
    return batch_dirs

def run_hdbet_batch(args):
    """Run HD-BET on a single batch."""
    batch_id, input_dir, output_dir, num_files = args
    
    print(f"[Batch {batch_id}] Starting HD-BET on {num_files} files...")
    
    cmd = [
        "hd-bet",
        "-i", str(input_dir),
        "-o", str(output_dir),
        "-device", "cuda",
        "--verbose"
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        # Count output files (HD-BET may add _bet suffix)
        output_files = list(output_dir.glob("*.nii.gz"))
        print(f"[Batch {batch_id}] Completed! Generated {len(output_files)} files (expected {num_files})")
        return batch_id, True, None, len(output_files), num_files
    except subprocess.CalledProcessError as e:
        print(f"[Batch {batch_id}] Failed: {e.stderr}")
        return batch_id, False, e.stderr, 0, num_files

def collect_outputs(batch_dirs):
    """Move all outputs from batch directories to final output directory.
    Handles HD-BET's _bet suffix by renaming back to original format.
    IMPORTANT: Only collects brain images (*_bet.nii.gz), ignores masks (*_bet_mask.nii.gz)
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    moved = 0
    renamed = 0
    skipped_masks = 0
    
    for batch_id, batch_input, batch_output, _ in batch_dirs:
        for f in batch_output.glob("*.nii.gz"):
            filename = f.name
            
            # Skip mask files (we only want the skull-stripped brain)
            if "_bet_mask.nii.gz" in filename:
                skipped_masks += 1
                continue
            
            # HD-BET adds _bet suffix (e.g., IXI002_0000_bet.nii.gz)
            # We need to rename back to IXI002_0000.nii.gz
            if "_bet.nii.gz" in filename:
                # Remove _bet suffix
                new_filename = filename.replace("_bet.nii.gz", ".nii.gz")
                renamed += 1
            else:
                new_filename = filename
            
            dest = OUTPUT_DIR / new_filename
            shutil.move(str(f), str(dest))
            moved += 1
    
    if renamed > 0:
        print(f"Note: Renamed {renamed} files (removed '_bet' suffix)")
    if skipped_masks > 0:
        print(f"Note: Skipped {skipped_masks} mask files (*_bet_mask.nii.gz)")
    
    return moved

def cleanup_temp():
    """Remove temporary batch directories."""
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)

def main():
    # Validate input
    if not INPUT_DIR.exists():
        print(f"ERROR: Input directory not found: {INPUT_DIR}")
        sys.exit(1)
    
    files = get_all_subjects()
    if not files:
        print(f"ERROR: No .nii.gz files found in {INPUT_DIR}")
        sys.exit(1)
    
    print(f"Found {len(files)} files to process")
    print(f"Using {NUM_WORKERS} parallel workers")
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    
    # Clean up any previous temp directories
    cleanup_temp()
    
    # Create batch directories
    print("Creating batch directories...")
    batch_dirs = create_batch_dirs(files, NUM_WORKERS)
    for batch_id, _, _, num_files in batch_dirs:
        print(f"  Batch {batch_id}: {num_files} files")
    print()
    
    # Run HD-BET in parallel
    print("Starting parallel HD-BET processing...")
    print("=" * 50)
    
    results = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(run_hdbet_batch, batch): batch for batch in batch_dirs}
        
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
    
    print("=" * 50)
    print()
    
    # Check results - now with per-batch verification
    failed = [r for r in results if not r[1]]
    mismatched = [r for r in results if r[1] and r[3] != r[4]]  # output_count != expected
    
    if failed:
        print(f"WARNING: {len(failed)} batch(es) failed:")
        for batch_id, _, error, _, _ in failed:
            print(f"  Batch {batch_id}: {error[:200] if error else 'Unknown error'}...")
        print()
    
    if mismatched:
        print(f"WARNING: {len(mismatched)} batch(es) have mismatched output counts:")
        for batch_id, _, _, actual, expected in mismatched:
            print(f"  Batch {batch_id}: expected {expected}, got {actual}")
        print()
    
    # Collect outputs
    print("Collecting outputs...")
    moved = collect_outputs(batch_dirs)
    print(f"Moved {moved} files to {OUTPUT_DIR}")
    
    # Cleanup
    print("Cleaning up temporary directories...")
    cleanup_temp()
    
    # Final summary
    print()
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Input files: {len(files)}")
    print(f"Output files: {moved}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    if moved == len(files):
        print("\n[OK] All files processed successfully!")
    else:
        print(f"\n⚠ Warning: {len(files) - moved} files may have failed")
        # Report which files are missing
        input_ids = {f.stem.replace("_0000", "") for f in files}
        output_ids = {f.stem.replace("_0000", "") for f in OUTPUT_DIR.glob("*.nii.gz")}
        missing_ids = input_ids - output_ids
        if missing_ids:
            print(f"\nMissing subjects ({len(missing_ids)}):")
            for mid in sorted(missing_ids)[:20]:  # Show first 20
                print(f"  - {mid}")
            if len(missing_ids) > 20:
                print(f"  ... and {len(missing_ids) - 20} more")
        sys.exit(1)

if __name__ == "__main__":
    main()
