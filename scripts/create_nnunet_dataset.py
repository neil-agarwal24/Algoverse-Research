"""
Create nnU-Net Dataset from Registered Brain Vessel Data
=========================================================
Converts registered outputs to nnU-Net format with proper naming,
stratified train/test split, and comprehensive validation.

Uses COSTA/CESAR-inferred vessel masks (from IXI MRA) as pseudo-labels
for training a T1+T2 → vessel segmentation model.

Requirements:
- pandas (run in costa_venv or environment with pandas installed)
- nibabel (for NIfTI file inspection)

Features:
- GLOBAL stable case IDs (assigned before split, reproducible across experiments)
- Stratified train/test split by site (ensures balanced representation)
- CV folds: Random over training cases (not stratified by site - usually fine)
- File validation (checks all inputs exist AND are cropped files)
- Proper train/test separation (imagesTs for prediction, test_labels for evaluation)
- Complete dataset.json with all metadata
- nnU-Net compatible splits_final.json
- Subject mapping and split files for reproducibility
- Optional strict QC filtering

Output Structure:
    nnUNet_raw/Dataset001_BrainVessels/
    ├── imagesTr/                    # Training images (T1 + T2)
    ├── labelsTr/                    # Training labels (masks)
    ├── imagesTs/                    # Test images (for nnUNetv2_predict)
    ├── dataset.json                 # nnU-Net metadata
    ├── subject_mapping.csv          # Full ID mapping
    └── splits_final.json            # nnU-Net CV splits (optional)
    
    test_labels/                     # Test labels (separate, for evaluation)
    splits/                          # Human-readable split files

Usage:
    python scripts/create_nnunet_dataset.py
    python scripts/create_nnunet_dataset.py --test-ratio 0.2
    python scripts/create_nnunet_dataset.py --strict-qc     # Exclude qa_warning subjects
    python scripts/create_nnunet_dataset.py --copy          # Copy instead of symlink
    python scripts/create_nnunet_dataset.py --dry-run       # Validate only
"""

import os
import json
import argparse
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict


def validate_files(df, require_cropped=True):
    """
    Validate all input files exist and are correct type.
    
    Args:
        df: DataFrame with file paths
        require_cropped: If True, verify files are *_cropped.nii.gz
    
    Returns:
        tuple: (valid_df, issues_list)
    """
    issues = []
    valid_rows = []
    
    for idx, row in df.iterrows():
        subject_id = row['subject_id']
        row_ok = True
        
        for col in ['t1_path', 't2_path', 'mask_path']:
            path = Path(row[col])
            
            # Check existence
            if not path.exists():
                issues.append({
                    'subject_id': subject_id,
                    'issue': 'missing',
                    'file_type': col,
                    'path': str(path)
                })
                row_ok = False
                continue
            
            # Check it's a cropped file (not full MRA-space)
            if require_cropped:
                filename = path.name
                expected_names = {
                    't1_path': 'T1_cropped.nii.gz',
                    't2_path': 'T2_cropped.nii.gz',
                    'mask_path': 'mask_cropped.nii.gz'
                }
                if filename != expected_names[col]:
                    issues.append({
                        'subject_id': subject_id,
                        'issue': 'wrong_file',
                        'file_type': col,
                        'expected': expected_names[col],
                        'got': filename
                    })
                    row_ok = False
        
        if row_ok:
            valid_rows.append(row)
    
    valid_df = pd.DataFrame(valid_rows)
    return valid_df, issues


def create_global_stable_ids(df, prefix="BrainVessels"):
    """
    Create GLOBALLY stable case IDs for ALL subjects BEFORE splitting.
    
    This ensures the same subject always gets the same ID regardless of
    train/test split ratio or random seed.
    
    IDs are assigned based on sorted subject_id for determinism.
    
    Args:
        df: DataFrame with 'subject_id' column
        prefix: Case name prefix
    
    Returns:
        DataFrame with 'case_id' and 'case_name' columns added
    """
    # Sort by subject_id for deterministic ordering
    df = df.sort_values('subject_id').reset_index(drop=True)
    
    # Assign sequential IDs (globally, before any split)
    df['case_id'] = [f"{i+1:03d}" for i in range(len(df))]
    df['case_name'] = [f"{prefix}_{cid}" for cid in df['case_id']]
    
    return df


def stratified_split(df, test_ratio=0.2, random_seed=42):
    """
    Stratified train/test split by site.
    
    IDs are already assigned globally, so splitting doesn't change them.
    
    Args:
        df: DataFrame with 'site' column and pre-assigned case IDs
        test_ratio: Fraction for test set (default 0.2 = 20%)
        random_seed: For reproducibility
    
    Returns:
        tuple: (train_df, test_df)
    """
    np.random.seed(random_seed)
    
    train_rows = []
    test_rows = []
    
    # Group by site
    sites = df['site'].unique()
    print(f"\nStratified split by {len(sites)} sites:")
    
    for site in sorted(sites):
        site_df = df[df['site'] == site].copy()
        n_site = len(site_df)
        n_test = max(1, int(n_site * test_ratio))  # At least 1 per site
        n_train = n_site - n_test
        
        # Shuffle deterministically (but IDs stay the same!)
        indices = site_df.index.tolist()
        np.random.shuffle(indices)
        
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
        test_rows.extend(site_df.loc[test_indices].to_dict('records'))
        train_rows.extend(site_df.loc[train_indices].to_dict('records'))
        
        print(f"  {site}: {n_train} train, {n_test} test (total {n_site})")
    
    train_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows)
    
    return train_df, test_df


def clean_output_directory(dir_path, dry_run=False):
    """
    Remove all files in output directory to prevent zombie files from previous runs.
    
    This is critical: if you run with 500 subjects, then re-run with 100 subjects,
    the old 400 files would remain and corrupt training.
    """
    dir_path = Path(dir_path)
    if not dir_path.exists():
        return 0
    
    # Count existing files
    existing_files = list(dir_path.glob('*.nii.gz'))
    if not existing_files:
        return 0
    
    if dry_run:
        return len(existing_files)
    
    # Remove all .nii.gz files (symlinks or real files)
    removed = 0
    for f in existing_files:
        try:
            f.unlink()
            removed += 1
        except Exception as e:
            print(f"  Warning: Could not remove {f}: {e}")
    
    return removed


def create_symlinks_or_copy(src, dst, use_symlinks=True):
    """Create symlink or copy file."""
    dst = Path(dst)
    src = Path(src)
    
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    
    if use_symlinks:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def process_training_subjects(df, images_dir, labels_dir, use_symlinks=True):
    """
    Process training subjects: create symlinks/copies with nnU-Net naming.
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    processed = []
    
    for _, row in df.iterrows():
        case_name = row['case_name']
        
        # Destination paths
        t1_dst = images_dir / f"{case_name}_0000.nii.gz"
        t2_dst = images_dir / f"{case_name}_0001.nii.gz"
        mask_dst = labels_dir / f"{case_name}.nii.gz"
        
        # Create links/copies
        create_symlinks_or_copy(row['t1_path'], t1_dst, use_symlinks)
        create_symlinks_or_copy(row['t2_path'], t2_dst, use_symlinks)
        create_symlinks_or_copy(row['mask_path'], mask_dst, use_symlinks)
        
        processed.append({
            'case_id': row['case_id'],
            'case_name': case_name,
            'subject_id': row['subject_id'],
            'site': row.get('site', 'unknown'),
            'split': 'train',
        })
    
    return processed


def process_test_subjects(df, images_dir, labels_dir, use_symlinks=True):
    """
    Process test subjects:
    - Images go to imagesTs/ (for nnUNetv2_predict)
    - Labels go to SEPARATE test_labels/ (for evaluation, NOT in nnU-Net folder)
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    processed = []
    
    for _, row in df.iterrows():
        case_name = row['case_name']
        
        # Destination paths
        t1_dst = images_dir / f"{case_name}_0000.nii.gz"
        t2_dst = images_dir / f"{case_name}_0001.nii.gz"
        mask_dst = labels_dir / f"{case_name}.nii.gz"  # Goes to test_labels/, not labelsTs/
        
        # Create links/copies
        create_symlinks_or_copy(row['t1_path'], t1_dst, use_symlinks)
        create_symlinks_or_copy(row['t2_path'], t2_dst, use_symlinks)
        create_symlinks_or_copy(row['mask_path'], mask_dst, use_symlinks)
        
        processed.append({
            'case_id': row['case_id'],
            'case_name': case_name,
            'subject_id': row['subject_id'],
            'site': row.get('site', 'unknown'),
            'split': 'test',
        })
    
    return processed


def create_dataset_json(output_base, num_training, num_test=0):
    """
    Create comprehensive dataset.json for nnU-Net.
    Includes optional backward-compatibility fields.
    
    Dataset name is extracted dynamically from output_base path.
    """
    # Extract dataset name from output path (e.g., Dataset002_BrainVessels568)
    dataset_name = Path(output_base).name
    
    dataset_json = {
        # Required fields
        "channel_names": {
            "0": "T1",
            "1": "T2"
        },
        "labels": {
            "background": 0,
            "vessel": 1
        },
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        
        # Recommended fields
        "name": dataset_name,
        "description": "Brain vessel segmentation from T1/T2 MRI. IXI dataset with COSTA/CESAR-inferred vessel masks (pseudo-labels from MRA).",
        "reference": "IXI Dataset (https://brain-development.org/ixi-dataset/) + COSTA-inferred vessel masks",
        "licence": "CC BY-SA 3.0",
        "release": datetime.now().strftime("%Y-%m-%d"),
        "numTest": num_test,
        
        # Reader/writer specification
        "overwrite_image_reader_writer": "SimpleITKIO",
        
        # Backward compatibility (older nnU-Net versions)
        "tensorImageSize": "3D",
        "modality": {
            "0": "T1",
            "1": "T2"
        }
    }
    
    json_path = Path(output_base) / 'dataset.json'
    with open(json_path, 'w') as f:
        json.dump(dataset_json, f, indent=2)
    
    return json_path


def create_splits_final_json(output_base, train_df, num_folds=5, random_seed=42):
    """
    Create nnU-Net compatible splits_final.json for cross-validation.
    
    Format: List of dicts, each with 'train' and 'val' keys containing case names.
    
    NOTE: Folds are created by random shuffle, NOT stratified by site.
    The train/test split IS stratified by site, but within-training CV folds
    are random. This is typically fine for large datasets with balanced sites.
    For strict site-balanced folds, modify this function to use stratified k-fold.
    """
    np.random.seed(random_seed)
    
    case_names = train_df['case_name'].tolist()
    np.random.shuffle(case_names)
    
    # Create folds
    folds = []
    fold_size = len(case_names) // num_folds
    
    for fold_idx in range(num_folds):
        # Validation set for this fold
        val_start = fold_idx * fold_size
        val_end = val_start + fold_size if fold_idx < num_folds - 1 else len(case_names)
        val_cases = case_names[val_start:val_end]
        
        # Training set is everything else
        train_cases = [c for c in case_names if c not in val_cases]
        
        folds.append({
            "train": train_cases,
            "val": val_cases
        })
    
    json_path = Path(output_base) / 'splits_final.json'
    with open(json_path, 'w') as f:
        json.dump(folds, f, indent=2)
    
    return json_path


def save_splits(output_base, train_df, test_df, splits_dir, test_labels_dir):
    """
    Save split information for reproducibility.
    """
    output_base = Path(output_base)
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Combined mapping (saved in nnU-Net folder)
    train_df_out = train_df.copy()
    test_df_out = test_df.copy()
    train_df_out['split'] = 'train'
    test_df_out['split'] = 'test'
    
    all_df = pd.concat([train_df_out, test_df_out], ignore_index=True)
    mapping_cols = ['case_id', 'case_name', 'subject_id', 'site', 'split']
    mapping_df = all_df[[c for c in mapping_cols if c in all_df.columns]]
    mapping_df = mapping_df.sort_values('case_id')
    mapping_df.to_csv(output_base / 'subject_mapping.csv', index=False)
    
    # Human-readable splits in splits_dir
    train_df[['subject_id', 'case_id', 'case_name', 'site']].sort_values('case_id').to_csv(
        splits_dir / 'train_subjects.csv', index=False
    )
    test_df[['subject_id', 'case_id', 'case_name', 'site']].sort_values('case_id').to_csv(
        splits_dir / 'test_subjects.csv', index=False
    )
    
    # Summary JSON
    split_summary = {
        'created': datetime.now().isoformat(),
        'total_subjects': len(all_df),
        'train_count': len(train_df),
        'test_count': len(test_df),
        'train_subjects': sorted(train_df['subject_id'].tolist()),
        'test_subjects': sorted(test_df['subject_id'].tolist()),
        'stratified_by': 'site',
        'random_seed': 42,
        'test_labels_location': str(test_labels_dir),
        'note': 'Case IDs are globally stable - same subject always gets same ID regardless of split ratio'
    }
    with open(splits_dir / 'split_info.json', 'w') as f:
        json.dump(split_summary, f, indent=2)
    
    return mapping_df


def create_nnunet_dataset(
    registered_csv='/home/ubuntu/COSTA/registered/registered_subjects.csv',
    output_base='/home/ubuntu/COSTA/nnUNet_raw/Dataset002_BrainVessels568',
    test_labels_dir='/home/ubuntu/COSTA/test_labels_568',
    splits_dir='/home/ubuntu/COSTA/splits_568',
    test_ratio=0.2,
    use_symlinks=True,
    strict_qc=False,
    dry_run=False,
    random_seed=42
):
    """
    Create complete nnU-Net dataset with stratified train/test split.
    
    IMPORTANT: This script cleans output directories before writing to prevent
    'zombie files' from previous runs with different subject counts.
    
    Args:
        registered_csv: Path to registered subjects CSV
        output_base: nnU-Net dataset output directory
        test_labels_dir: Directory for test labels (separate from nnU-Net folder)
        splits_dir: Directory to save split files
        test_ratio: Fraction for test set (default 0.2)
        use_symlinks: Use symlinks (True) or copy files (False)
        strict_qc: If True, exclude qa_warning subjects (only include qc_status='success')
        dry_run: Validate only, don't create files
        random_seed: Random seed for reproducibility
    """
    print("=" * 70)
    print("nnU-Net DATASET CREATION")
    print("=" * 70)
    
    # -------------------------------------------------------------------------
    # Step 1: Load data
    # -------------------------------------------------------------------------
    print(f"\n[1/7] Loading subjects from {registered_csv}")
    df = pd.read_csv(registered_csv)
    print(f"  Loaded {len(df)} subjects")
    
    # -------------------------------------------------------------------------
    # Step 2: Apply QC filter
    # -------------------------------------------------------------------------
    print(f"\n[2/7] Applying QC filter (strict={strict_qc})...")
    initial_count = len(df)
    
    if strict_qc:
        # Strict: only qc_status == 'success'
        if 'qc_status' in df.columns:
            df = df[df['qc_status'] == 'success'].copy()
            print(f"  Strict QC: kept only 'success' status")
        elif 'qc_passed' in df.columns:
            df = df[df['qc_passed'] == True].copy()
    else:
        # Normal: include passed QC (success + warnings with geometry OK)
        if 'qc_passed' in df.columns:
            df = df[df['qc_passed'] == True].copy()
    
    print(f"  After QC filter: {len(df)} subjects (excluded {initial_count - len(df)})")
    
    # -------------------------------------------------------------------------
    # Step 3: Validate all files exist AND are cropped
    # -------------------------------------------------------------------------
    print(f"\n[3/7] Validating input files...")
    valid_df, issues = validate_files(df, require_cropped=True)
    
    if issues:
        print(f"  WARNING: {len(issues)} issues found:")
        for issue in issues[:5]:
            if issue['issue'] == 'missing':
                print(f"    - {issue['subject_id']}: MISSING {issue['file_type']}")
            else:
                print(f"    - {issue['subject_id']}: WRONG FILE {issue['got']} (expected {issue['expected']})")
        if len(issues) > 5:
            print(f"    ... and {len(issues) - 5} more")
        print(f"  Continuing with {len(valid_df)} valid subjects")
    else:
        print(f"  ✅ All {len(valid_df)} subjects have valid cropped files")
    
    if len(valid_df) == 0:
        print("❌ No valid subjects found. Exiting.")
        return None
    
    # -------------------------------------------------------------------------
    # Step 4: Assign GLOBAL stable case IDs (BEFORE splitting!)
    # -------------------------------------------------------------------------
    print(f"\n[4/7] Assigning GLOBAL stable case IDs...")
    valid_df = create_global_stable_ids(valid_df, prefix="BrainVessels")
    print(f"  IDs assigned: BrainVessels_001 to BrainVessels_{len(valid_df):03d}")
    print(f"  Note: IDs are stable - same subject always gets same ID regardless of split")
    
    # -------------------------------------------------------------------------
    # Step 5: Stratified split (IDs already assigned, won't change)
    # -------------------------------------------------------------------------
    print(f"\n[5/7] Creating stratified train/test split (test_ratio={test_ratio})...")
    train_df, test_df = stratified_split(valid_df, test_ratio=test_ratio, random_seed=random_seed)
    
    print(f"\n  Split summary:")
    print(f"    Train: {len(train_df)} subjects ({100*(1-test_ratio):.0f}%)")
    print(f"    Test:  {len(test_df)} subjects ({100*test_ratio:.0f}%)")
    
    # Show ID ranges (they're interleaved now, not sequential blocks)
    train_ids = sorted([int(x) for x in train_df['case_id']])
    test_ids = sorted([int(x) for x in test_df['case_id']])
    print(f"\n  Train case IDs: {len(train_ids)} cases (e.g., {train_ids[:3]}...{train_ids[-3:]})")
    print(f"  Test case IDs:  {len(test_ids)} cases (e.g., {test_ids[:3]}...{test_ids[-3:]})")
    
    # -------------------------------------------------------------------------
    # Step 6: Create files (or dry run)
    # -------------------------------------------------------------------------
    output_base = Path(output_base)
    test_labels_dir = Path(test_labels_dir)
    
    # Check for existing files (zombie prevention)
    dirs_to_clean = [
        output_base / 'imagesTr',
        output_base / 'labelsTr', 
        output_base / 'imagesTs',
        test_labels_dir,
    ]
    
    existing_counts = {}
    for d in dirs_to_clean:
        count = clean_output_directory(d, dry_run=True)
        if count > 0:
            existing_counts[str(d)] = count
    
    if existing_counts:
        print(f"\n  WARNING: Found existing files (will be cleaned to prevent zombies):")
        for d, count in existing_counts.items():
            print(f"    {d}: {count} files")
    
    if dry_run:
        print(f"\n[6/7] DRY RUN - Skipping file creation")
        print(f"  Would create {len(train_df) * 2} training image files + {len(train_df)} labels")
        print(f"  Would create {len(test_df) * 2} test image files")
        print(f"  Would create {len(test_df)} test labels in {test_labels_dir}")
        if existing_counts:
            total_existing = sum(existing_counts.values())
            print(f"  Would REMOVE {total_existing} existing files first (zombie prevention)")
    else:
        print(f"\n[6/7] Creating nnU-Net dataset structure...")
        
        # Clean existing files to prevent zombies from previous runs
        if existing_counts:
            print(f"  Cleaning existing files to prevent zombies...")
            for d in dirs_to_clean:
                removed = clean_output_directory(d, dry_run=False)
                if removed > 0:
                    print(f"    Removed {removed} files from {d}")
        
        # Training data
        print(f"  Creating training set ({len(train_df)} subjects)...")
        train_processed = process_training_subjects(
            train_df,
            output_base / 'imagesTr',
            output_base / 'labelsTr',
            use_symlinks=use_symlinks
        )
        
        # Test data (images in nnU-Net folder, labels SEPARATE)
        print(f"  Creating test set ({len(test_df)} subjects)...")
        print(f"    Images → {output_base / 'imagesTs'}")
        print(f"    Labels → {test_labels_dir} (separate for evaluation)")
        test_processed = process_test_subjects(
            test_df,
            output_base / 'imagesTs',
            test_labels_dir,  # NOT in nnU-Net folder!
            use_symlinks=use_symlinks
        )
        
        # Dataset JSON
        print(f"  Creating dataset.json...")
        create_dataset_json(output_base, num_training=len(train_df), num_test=len(test_df))
        
        # nnU-Net splits_final.json (for CV)
        print(f"  Creating splits_final.json (5-fold CV)...")
        create_splits_final_json(output_base, train_df, num_folds=5, random_seed=random_seed)
        
        # Save human-readable splits
        print(f"  Saving split information...")
        save_splits(output_base, train_df, test_df, splits_dir, test_labels_dir)
    
    # -------------------------------------------------------------------------
    # Step 7: Summary
    # -------------------------------------------------------------------------
    print(f"\n[7/7] Summary")
    print("=" * 70)
    print("nnU-Net DATASET CREATED SUCCESSFULLY")
    print("=" * 70)
    print(f"\nDataset location: {output_base}")
    print(f"  imagesTr/:        {len(train_df) * 2} files (T1 + T2)")
    print(f"  labelsTr/:        {len(train_df)} files")
    print(f"  imagesTs/:        {len(test_df) * 2} files")
    print(f"  dataset.json")
    print(f"  splits_final.json (5-fold CV)")
    print(f"  subject_mapping.csv")
    
    print(f"\nTest labels (for evaluation): {test_labels_dir}")
    print(f"  {len(test_df)} label files")
    
    print(f"\nSplit files: {splits_dir}")
    print(f"  train_subjects.csv")
    print(f"  test_subjects.csv")
    print(f"  split_info.json")
    
    print(f"\nSettings:")
    print(f"  Method: {'Symlinks' if use_symlinks else 'File copies'}")
    print(f"  Random seed: {random_seed}")
    print(f"  Strict QC: {strict_qc}")
    print("=" * 70)
    
    # Site distribution summary
    print("\nSite distribution:")
    print("  Train:")
    for site, count in sorted(train_df['site'].value_counts().items()):
        print(f"    {site}: {count}")
    print("  Test:")
    for site, count in sorted(test_df['site'].value_counts().items()):
        print(f"    {site}: {count}")
    
    # Extract dataset ID from folder name (e.g., Dataset002_BrainVessels568 -> 002)
    dataset_folder = Path(output_base).name
    dataset_id = ''.join(c for c in dataset_folder.split('_')[0].replace('Dataset', '') if c.isdigit()) or '001'
    preprocessed_path = Path(output_base).parent.parent / 'nnUNet_preprocessed' / dataset_folder
    
    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("1. Verify dataset:")
    print(f"   ls -la {output_base}/")
    print(f"   cat {output_base}/dataset.json")
    print("")
    print("2. Set environment variables:")
    print("   export nnUNet_raw=/home/ubuntu/COSTA/nnUNet_raw")
    print("   export nnUNet_preprocessed=/home/ubuntu/COSTA/nnUNet_preprocessed")
    print("   export nnUNet_results=/home/ubuntu/COSTA/nnUNet_results")
    print("")
    print("3. Run nnU-Net preprocessing:")
    print(f"   nnUNetv2_plan_and_preprocess -d {dataset_id} --verify_dataset_integrity")
    print("")
    print("4. IMPORTANT: To enforce your custom splits, copy splits_final.json:")
    print(f"   cp {output_base}/splits_final.json \\")
    print(f"      {preprocessed_path}/")
    print("   (Do this AFTER preprocessing but BEFORE training)")
    print("")
    print("5. After training, evaluate on test set:")
    print(f"   nnUNetv2_predict -i {output_base}/imagesTs -o predictions/ -d {dataset_id} ...")
    print(f"   # Compare predictions/ vs {test_labels_dir}/")
    print("=" * 70)
    
    return {
        'train_count': len(train_df),
        'test_count': len(test_df),
        'train_df': train_df,
        'test_df': test_df,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Create nnU-Net dataset with stratified train/test split',
        epilog='''
IMPORTANT: This script cleans output directories before writing to prevent
'zombie files' from previous runs. If you re-run with fewer subjects, old
files are automatically removed.

Defaults are for Dataset002 (568 subjects) to avoid overwriting Dataset001.
'''
    )
    parser.add_argument(
        '--csv', type=str,
        default='/home/ubuntu/COSTA/registered/registered_subjects.csv',
        help='Path to registered subjects CSV'
    )
    parser.add_argument(
        '--output', type=str,
        default='/home/ubuntu/COSTA/nnUNet_raw/Dataset002_BrainVessels568',
        help='Output directory for nnU-Net dataset (default: Dataset002_BrainVessels568)'
    )
    parser.add_argument(
        '--test-labels-dir', type=str,
        default='/home/ubuntu/COSTA/test_labels_568',
        help='Directory for test labels (default: test_labels_568)'
    )
    parser.add_argument(
        '--splits-dir', type=str,
        default='/home/ubuntu/COSTA/splits_568',
        help='Directory to save split files (default: splits_568)'
    )
    parser.add_argument(
        '--test-ratio', type=float, default=0.2,
        help='Fraction of data for test set (default: 0.2)'
    )
    parser.add_argument(
        '--copy', action='store_true',
        help='Copy files instead of creating symlinks'
    )
    parser.add_argument(
        '--strict-qc', action='store_true',
        help='Exclude qa_warning subjects (only include success)'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Validate only, do not create files'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    create_nnunet_dataset(
        registered_csv=args.csv,
        output_base=args.output,
        test_labels_dir=args.test_labels_dir,
        splits_dir=args.splits_dir,
        test_ratio=args.test_ratio,
        use_symlinks=not args.copy,
        strict_qc=args.strict_qc,
        dry_run=args.dry_run,
        random_seed=args.seed
    )
