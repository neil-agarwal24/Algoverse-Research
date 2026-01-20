#!/usr/bin/env python3
"""
Create Inference Subjects CSV
=============================
Generate CSV mapping all 568 IXI subjects with COSTA-inferred vessel masks
to their T1, T2, skull-stripped MRA, and mask paths.

Notes:
- Uses skull-stripped MRA as reference (matches vessel mask geometry: 512x512x100)
- Vessel masks were generated from skull-stripped MRA, NOT original COSTA MRA
- Strict filename filtering to avoid ghost files
- registration.py requires both T1 and T2 (no T1-only mode supported)

Output: /home/ubuntu/COSTA/inference_subjects.csv
"""

import os
import re
import glob
import pandas as pd
from pathlib import Path


# Paths
VESSEL_MASKS_DIR = "/home/ubuntu/COSTA/costa_inference/vessel_masks"
SKULL_STRIPPED_DIR = "/home/ubuntu/COSTA/costa_inference/skull_stripped"
T1_DIR = "/home/ubuntu/COSTA/IXI_Dataset/T1"
T2_DIR = "/home/ubuntu/COSTA/IXI_Dataset/T2"
REGISTERED_DIR = "/home/ubuntu/COSTA/registered"
OUTPUT_CSV = "/home/ubuntu/COSTA/inference_subjects.csv"


def is_valid_mask_filename(filename):
    """
    Check if mask filename is valid (not a ghost file).
    
    Valid: IXI002.nii.gz, IXI002_0000.nii.gz
    Invalid: IXI002_mask_0000.nii.gz, IXI002_mask.nii.gz (ghost files)
    """
    basename = os.path.basename(filename)
    # Reject if "mask" appears in filename (ghost file signature)
    if 'mask' in basename.lower():
        return False
    # Must match: IXI### with optional _0000 suffix
    return bool(re.match(r'^IXI\d+(_0000)?\.nii\.gz$', basename))


def extract_subject_id(filename):
    """Extract subject ID (e.g., IXI002) from filename."""
    basename = os.path.basename(filename)
    match = re.match(r'^(IXI\d+)', basename)
    return match.group(1) if match else None


def find_t1_t2_paths(subject_id):
    """
    Find T1 and T2 paths for a subject.
    T1/T2 filenames: IXI{id}-{site}-{session}-T1.nii.gz
    
    Warns if multiple matches found (picks first, sorted).
    """
    t1_pattern = os.path.join(T1_DIR, f"{subject_id}-*-T1.nii.gz")
    t2_pattern = os.path.join(T2_DIR, f"{subject_id}-*-T2.nii.gz")
    
    t1_matches = sorted(glob.glob(t1_pattern))
    t2_matches = sorted(glob.glob(t2_pattern))
    
    # Warn on multiple matches
    if len(t1_matches) > 1:
        print(f"  Warning: Multiple T1 for {subject_id}: {[os.path.basename(x) for x in t1_matches]}")
    if len(t2_matches) > 1:
        print(f"  Warning: Multiple T2 for {subject_id}: {[os.path.basename(x) for x in t2_matches]}")
    
    t1_path = t1_matches[0] if t1_matches else None
    t2_path = t2_matches[0] if t2_matches else None
    
    return t1_path, t2_path


def find_mra_path(subject_id):
    """
    Find skull-stripped MRA path with fallback.
    
    Primary: {subject_id}_0000.nii.gz
    Fallback: {subject_id}.nii.gz
    """
    primary = os.path.join(SKULL_STRIPPED_DIR, f"{subject_id}_0000.nii.gz")
    fallback = os.path.join(SKULL_STRIPPED_DIR, f"{subject_id}.nii.gz")
    
    if os.path.exists(primary):
        return primary
    elif os.path.exists(fallback):
        return fallback
    return None


def extract_site_from_path(t1_path):
    """Extract site (Guys/HH/IOP) from T1 filename."""
    if not t1_path:
        return None
    basename = os.path.basename(t1_path)
    # Format: IXI{id}-{site}-{session}-T1.nii.gz
    parts = basename.split('-')
    if len(parts) >= 2:
        return parts[1]
    return None


def is_already_registered(subject_id):
    """Check if subject already has registration outputs."""
    qa_file = os.path.join(REGISTERED_DIR, subject_id, "QA", "metrics.json")
    return os.path.exists(qa_file)


def main():
    print("=" * 60)
    print("Creating Inference Subjects CSV")
    print("=" * 60)
    
    # Get all vessel masks (strict filename filter to avoid ghost files)
    all_mask_files = sorted(glob.glob(os.path.join(VESSEL_MASKS_DIR, "IXI*.nii.gz")))
    valid_mask_files = [f for f in all_mask_files if is_valid_mask_filename(f)]
    ghost_files = [f for f in all_mask_files if not is_valid_mask_filename(f)]
    
    # Report ghost/invalid files separately
    if ghost_files:
        print(f"\nWarning: Skipped {len(ghost_files)} ghost/invalid mask files:")
        for gf in ghost_files[:5]:
            print(f"  - {os.path.basename(gf)}")
        if len(ghost_files) > 5:
            print(f"  ... and {len(ghost_files) - 5} more")
    
    # Deduplicate: if both IXI###.nii.gz and IXI###_0000.nii.gz exist, prefer non-_0000 variant
    # (matches COSTA inference output convention: IXI###.nii.gz)
    seen_subjects = {}
    for mf in valid_mask_files:
        subj = extract_subject_id(mf)
        if subj:
            basename = os.path.basename(mf)
            # Prefer non-_0000 variant (matches COSTA output naming)
            if subj not in seen_subjects:
                seen_subjects[subj] = mf
            elif '_0000' not in basename and '_0000' in os.path.basename(seen_subjects[subj]):
                seen_subjects[subj] = mf  # Replace with non-_0000 variant
    
    # Report duplicates separately
    duplicate_count = len(valid_mask_files) - len(seen_subjects)
    if duplicate_count > 0:
        print(f"\nNote: Deduplicated {duplicate_count} filename variants (kept non-_0000 where both exist)")
    
    mask_files = list(seen_subjects.values())
    
    print(f"\nFound {len(mask_files)} valid vessel masks")
    
    records = []
    missing_t1 = []
    missing_t2 = []
    missing_mra = []
    
    for mask_path in mask_files:
        subject_id = extract_subject_id(mask_path)
        if not subject_id:
            print(f"  Warning: Could not parse subject ID from {mask_path}")
            continue
        
        # Find T1/T2
        t1_path, t2_path = find_t1_t2_paths(subject_id)
        
        # Skull-stripped MRA path (with fallback)
        mra_path = find_mra_path(subject_id)
        
        # Extract site
        site = extract_site_from_path(t1_path) or "Unknown"
        
        # Check for missing files
        has_t1 = t1_path is not None and os.path.exists(t1_path)
        has_t2 = t2_path is not None and os.path.exists(t2_path)
        has_mra = mra_path is not None and os.path.exists(mra_path)
        has_mask = os.path.exists(mask_path)
        
        if not has_t1:
            missing_t1.append(subject_id)
        if not has_t2:
            missing_t2.append(subject_id)
        if not has_mra:
            missing_mra.append(subject_id)
        
        # Check if already registered
        already_registered = is_already_registered(subject_id)
        
        # Validation flags (registration.py requires T1+T2, no T1-only mode)
        all_valid = has_t1 and has_t2 and has_mra and has_mask
        
        records.append({
            'subject_id': subject_id,
            'site': site,
            't1_path': t1_path or '',
            't2_path': t2_path or '',
            'mra_path': mra_path or '',
            'mask_path': mask_path,
            'has_t1': has_t1,
            'has_t2': has_t2,
            'has_mra': has_mra,
            'all_valid': all_valid,
            'all_validated': all_valid,  # Required by registration.py (line 880)
            'already_registered': already_registered,
        })
    
    # Create DataFrame
    df = pd.DataFrame(records)
    
    # Summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print('=' * 60)
    print(f"Total subjects with masks: {len(df)}")
    print(f"Subjects with all files valid (T1+T2): {df['all_valid'].sum()}")
    print(f"Already registered: {df['already_registered'].sum()}")
    print(f"Need registration (T1+T2): {(df['all_valid'] & ~df['already_registered']).sum()}")
    
    if missing_t1:
        print(f"\nWARNING: Missing T1 ({len(missing_t1)}): {missing_t1[:5]}{'...' if len(missing_t1) > 5 else ''}")
    if missing_t2:
        print(f"WARNING: Missing T2 ({len(missing_t2)}): {missing_t2}")
    if missing_mra:
        print(f"WARNING: Missing MRA ({len(missing_mra)}): {missing_mra[:5]}{'...' if len(missing_mra) > 5 else ''}")
    
    # Site distribution
    print(f"\nSite distribution:")
    for site, count in df['site'].value_counts().items():
        registered = df[(df['site'] == site) & df['already_registered']].shape[0]
        pending = df[(df['site'] == site) & df['all_valid'] & ~df['already_registered']].shape[0]
        print(f"  {site}: {count} total, {registered} registered, {pending} pending")
    
    # Save CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to: {OUTPUT_CSV}")
    
    # Also create a simple list of subjects needing registration
    pending_df = df[df['all_valid'] & ~df['already_registered']]
    pending_list_path = "/home/ubuntu/COSTA/subjects_to_register.txt"
    with open(pending_list_path, 'w') as f:
        for subj in pending_df['subject_id']:
            f.write(f"{subj}\n")
    print(f"Pending subjects list: {pending_list_path} ({len(pending_df)} subjects)")
    
    print("\nDone!")
    return df


if __name__ == "__main__":
    main()
