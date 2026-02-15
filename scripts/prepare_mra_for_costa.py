#!/usr/bin/env python3
"""
Prepare MRA images for COSTA/CESAR inference.
Creates symlinks with proper naming convention: CASENAME_0000.nii.gz
Also saves subjects.txt for use in Phase 9 registration.
"""

import os
import sys
import shutil
from pathlib import Path

# Directories
MRA_DIR = Path("/home/ubuntu/COSTA/IXI_Dataset/MRA")
T1_DIR = Path("/home/ubuntu/COSTA/IXI_Dataset/T1")
T2_DIR = Path("/home/ubuntu/COSTA/IXI_Dataset/T2")
BASE_DIR = Path("/home/ubuntu/COSTA/costa_inference")
OUTPUT_DIR = BASE_DIR / "input"

def get_subject_id(filename):
    """Extract subject ID (e.g., IXI002) from filename."""
    return filename.split('-')[0]

def main():
    # Validate input directories exist
    for name, path in [("MRA", MRA_DIR), ("T1", T1_DIR), ("T2", T2_DIR)]:
        if not path.exists():
            print(f"ERROR: {name} directory not found: {path}")
            sys.exit(1)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get all MRA files
    mra_files = {get_subject_id(f.name): f for f in MRA_DIR.glob("*.nii.gz")}
    t1_subjects = {get_subject_id(f.name) for f in T1_DIR.glob("*.nii.gz")}
    t2_subjects = {get_subject_id(f.name) for f in T2_DIR.glob("*.nii.gz")}
    
    # Validate we found files (fail fast if empty)
    if len(mra_files) == 0:
        print(f"ERROR: No MRA files found in {MRA_DIR}")
        sys.exit(1)
    if len(t1_subjects) == 0:
        print(f"ERROR: No T1 files found in {T1_DIR}")
        sys.exit(1)
    if len(t2_subjects) == 0:
        print(f"ERROR: No T2 files found in {T2_DIR}")
        sys.exit(1)
    
    # Find subjects with all three modalities
    complete_subjects = set(mra_files.keys()) & t1_subjects & t2_subjects
    sorted_subjects = sorted(complete_subjects)
    
    if len(complete_subjects) == 0:
        print("ERROR: No subjects found with all three modalities (MRA, T1, T2)")
        sys.exit(1)
    
    print(f"Found {len(mra_files)} MRA files")
    print(f"Found {len(t1_subjects)} T1 subjects")
    print(f"Found {len(t2_subjects)} T2 subjects")
    print(f"Found {len(complete_subjects)} subjects with all modalities")
    print()
    
    # Create symlinks for complete subjects
    created = 0
    for subject_id in sorted_subjects:
        mra_path = mra_files[subject_id]
        # COSTA expects: CASENAME_0000.nii.gz format
        output_path = OUTPUT_DIR / f"{subject_id}_0000.nii.gz"
        
        # Safety: only remove existing symlinks, not real files
        if output_path.exists():
            if output_path.is_symlink():
                output_path.unlink()
            else:
                print(f"ERROR: {output_path} exists and is not a symlink. Refusing to delete.")
                sys.exit(1)
        
        # Create symlink (faster than copying)
        output_path.symlink_to(mra_path)
        created += 1
    
    # Save subjects list for Phase 9 registration
    subjects_file = BASE_DIR / "subjects.txt"
    with open(subjects_file, 'w') as f:
        for subject_id in sorted_subjects:
            f.write(f"{subject_id}\n")
    
    print(f"Created {created} symlinks in {OUTPUT_DIR}")
    print(f"Saved subject list to {subjects_file}")
    print(f"\nReady for COSTA inference!")
    print(f"  Input folder: {OUTPUT_DIR}")
    print(f"  Subjects file: {subjects_file} ({len(sorted_subjects)} subjects)")

if __name__ == "__main__":
    main()
