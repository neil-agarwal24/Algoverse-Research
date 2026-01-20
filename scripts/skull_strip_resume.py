#!/usr/bin/env python3
"""
Resume skull stripping - processes remaining files sequentially.
Skips already-completed files.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

# Configuration
INPUT_DIR = Path("/home/ubuntu/COSTA/costa_inference/input")
OUTPUT_DIR = Path("/home/ubuntu/COSTA/costa_inference/skull_stripped")
TEMP_DIR = Path("/home/ubuntu/COSTA/costa_inference/temp_batches")

def collect_existing_outputs():
    """Move any completed outputs from temp batches to final directory.
    Collects from both batch_* directories AND remaining directory.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    moved = 0
    
    # Collect from batch_* directories
    for batch_dir in sorted(TEMP_DIR.glob("batch_*")):
        batch_output = batch_dir / "output"
        if batch_output.exists():
            for f in batch_output.glob("*.nii.gz"):
                dest = OUTPUT_DIR / f.name
                if not dest.exists():
                    shutil.move(str(f), str(dest))
                    moved += 1
    
    # Also collect from remaining directory (in case of restart after crash)
    remain_output = TEMP_DIR / "remaining" / "output"
    if remain_output.exists():
        for f in remain_output.glob("*.nii.gz"):
            dest = OUTPUT_DIR / f.name
            if not dest.exists():
                shutil.move(str(f), str(dest))
                moved += 1
    
    return moved

def get_remaining_files():
    """Get list of input files that haven't been processed yet."""
    input_files = set(f.name for f in INPUT_DIR.glob("*.nii.gz"))
    output_files = set(f.name for f in OUTPUT_DIR.glob("*.nii.gz"))
    
    remaining = input_files - output_files
    return sorted(remaining)

def main():
    print("=" * 50, flush=True)
    print("SKULL STRIPPING - RESUME MODE", flush=True)
    print("=" * 50, flush=True)
    print(flush=True)
    
    # Step 1: Collect any existing outputs from temp batches
    print("Step 1: Collecting existing outputs from temp batches...", flush=True)
    moved = collect_existing_outputs()
    print(f"  Moved {moved} files to {OUTPUT_DIR}", flush=True)
    
    # Step 2: Check what's remaining
    print(flush=True)
    print("Step 2: Checking remaining files...", flush=True)
    total_input = len(list(INPUT_DIR.glob("*.nii.gz")))
    total_output = len(list(OUTPUT_DIR.glob("*.nii.gz")))
    remaining = get_remaining_files()
    
    print(f"  Total input files: {total_input}", flush=True)
    print(f"  Already completed: {total_output}", flush=True)
    print(f"  Remaining: {len(remaining)}", flush=True)
    
    if not remaining:
        print(flush=True)
        print("[OK] All files already processed!", flush=True)
        return
    
    # Step 3: Create temp directory for remaining files
    print(flush=True)
    print("Step 3: Preparing remaining files...", flush=True)
    remain_input = TEMP_DIR / "remaining" / "input"
    remain_output = TEMP_DIR / "remaining" / "output"
    
    # Clean up old remaining dir if exists
    if (TEMP_DIR / "remaining").exists():
        shutil.rmtree(TEMP_DIR / "remaining")
    
    remain_input.mkdir(parents=True, exist_ok=True)
    remain_output.mkdir(parents=True, exist_ok=True)
    
    # Create symlinks for remaining files
    for fname in remaining:
        src = INPUT_DIR / fname
        link = remain_input / fname
        link.symlink_to(src.resolve())
    
    print(f"  Created {len(remaining)} symlinks in {remain_input}", flush=True)
    
    # Step 4: Run HD-BET on remaining files (SEQUENTIAL - one process)
    print(flush=True)
    print("Step 4: Running HD-BET on remaining files...", flush=True)
    print(f"  This will take approximately {len(remaining) * 12 // 60} minutes", flush=True)
    print("=" * 50, flush=True)
    
    cmd = [
        "hd-bet",
        "-i", str(remain_input),
        "-o", str(remain_output),
        "-device", "cuda",
        "--verbose"
    ]
    
    try:
        result = subprocess.run(cmd, check=True)
        print("=" * 50, flush=True)
        print("HD-BET completed!", flush=True)
    except subprocess.CalledProcessError as e:
        print(f"HD-BET failed with error: {e}", flush=True)
        # Save any partial progress before exiting
        print("Saving partial progress...", flush=True)
        partial_saved = 0
        for f in remain_output.glob("*.nii.gz"):
            dest = OUTPUT_DIR / f.name
            if not dest.exists():
                shutil.move(str(f), str(dest))
                partial_saved += 1
        print(f"  Saved {partial_saved} files before crash", flush=True)
        print("Temp files preserved in:", TEMP_DIR, flush=True)
        sys.exit(1)
    
    # Step 5: Move outputs to final directory (with collision check)
    print(flush=True)
    print("Step 5: Collecting outputs...", flush=True)
    final_moved = 0
    skipped = 0
    for f in remain_output.glob("*.nii.gz"):
        dest = OUTPUT_DIR / f.name
        if dest.exists():
            skipped += 1
            print(f"  WARNING: Skipping {f.name} (already exists in output)", flush=True)
        else:
            shutil.move(str(f), str(dest))
            final_moved += 1
    
    print(f"  Moved {final_moved} files to {OUTPUT_DIR}", flush=True)
    if skipped > 0:
        print(f"  Skipped {skipped} files (already existed)", flush=True)
    
    # Verify output count before cleanup
    print(flush=True)
    print("Step 6: Verifying outputs...", flush=True)
    final_count = len(list(OUTPUT_DIR.glob("*.nii.gz")))
    expected_new = len(remaining)
    actual_new = len(list(remain_output.glob("*.nii.gz")))  # Any files left (not moved)
    
    # Check for missing files
    output_names = set(f.name for f in OUTPUT_DIR.glob("*.nii.gz"))
    expected_names = set(f.name for f in INPUT_DIR.glob("*.nii.gz"))
    missing = expected_names - output_names
    
    if missing:
        print(f"  ⚠ WARNING: {len(missing)} files missing:", flush=True)
        for m in sorted(missing)[:20]:
            print(f"    - {m}", flush=True)
        if len(missing) > 20:
            print(f"    ... and {len(missing) - 20} more", flush=True)
        print(flush=True)
        print("  Temp files preserved for investigation:", TEMP_DIR, flush=True)
        # Don't cleanup - preserve evidence
    else:
        # Step 7: Cleanup (only if 100% successful)
        print(flush=True)
        print("Step 7: Cleaning up...", flush=True)
        shutil.rmtree(TEMP_DIR)
        print("  Removed temp directories", flush=True)
    
    # Final summary
    print(flush=True)
    print("=" * 50, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 50, flush=True)
    print(f"Total output files: {final_count}", flush=True)
    print(f"Expected: {total_input}", flush=True)
    
    if final_count == total_input:
        print("\n[OK] All files processed successfully!", flush=True)
    else:
        print(f"\n⚠ Warning: {total_input - final_count} files may have failed", flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
