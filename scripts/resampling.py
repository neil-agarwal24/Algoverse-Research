"""
Resampling Script for Brain Vessel Segmentation Pipeline
=========================================================
Resamples T1, T2, and vessel mask NIfTI files to uniform isotropic spacing
while preserving orientation and spatial alignment.

Uses nibabel.processing.resample_to_output for correct world-space resampling.
"""

import os
import numpy as np
import nibabel as nib
from nibabel.processing import resample_to_output
import pandas as pd
from tqdm import tqdm


def resample_nifti(input_path, output_path, target_spacing=(1.0, 1.0, 1.0), is_label=False):
    """
    Resample a NIfTI image to target spacing while preserving orientation.
    
    Uses world-space resampling to correctly handle:
    - Rotation and shear in affine matrix
    - Axis flips (negative diagonal elements)
    - sform/qform coordinate system codes
    
    Args:
        input_path: Path to input NIfTI file
        output_path: Path to save resampled NIfTI file  
        target_spacing: Target voxel size in mm (x, y, z)
        is_label: If True, use nearest-neighbor interpolation (for binary masks)
    
    Returns:
        dict: Metadata about the resampling (original/new shapes, spacings)
    
    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If input spacing is invalid
    """
    # Validate input exists
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    # Load image
    nii = nib.load(input_path)
    original_shape = nii.shape
    original_spacing = nii.header.get_zooms()[:3]
    
    # Validate spacing
    if any(s <= 0 for s in original_spacing):
        raise ValueError(f"Invalid spacing in {input_path}: {original_spacing}")
    
    # Interpolation order: 0=nearest (labels), 1=linear (images)
    order = 0 if is_label else 1
    
    # Resample in world space - correctly handles rotation/orientation
    resampled = resample_to_output(nii, voxel_sizes=target_spacing, order=order)
    
    # For labels: ensure integer dtype and binary values
    if is_label:
        data = np.round(resampled.get_fdata()).astype(np.uint8)
        # Preserve header but update with new data
        resampled = nib.Nifti1Image(data, resampled.affine, resampled.header)
        resampled.header.set_data_dtype(np.uint8)
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save resampled image
    nib.save(resampled, output_path)
    
    # Return metadata for logging
    return {
        'original_shape': original_shape,
        'new_shape': resampled.shape,
        'original_spacing': tuple(float(s) for s in original_spacing),
        'new_spacing': target_spacing
    }


def validate_resampled_alignment(t1_path, t2_path, mask_path):
    """
    Verify that resampled images are spatially aligned.
    
    Checks:
    - Shapes match (or are compatible)
    - Affines are similar (within tolerance)
    
    Args:
        t1_path, t2_path, mask_path: Paths to resampled NIfTI files
    
    Returns:
        dict: Validation results with shape/affine info
    """
    t1 = nib.load(t1_path)
    t2 = nib.load(t2_path)
    mask = nib.load(mask_path)
    
    results = {
        't1_shape': t1.shape,
        't2_shape': t2.shape,
        'mask_shape': mask.shape,
        'shapes_match': t1.shape == t2.shape == mask.shape,
        'affines_close': (
            np.allclose(t1.affine, t2.affine, atol=1e-4) and
            np.allclose(t1.affine, mask.affine, atol=1e-4)
        )
    }
    
    return results


# =============================================================================
# Main Processing
# =============================================================================
if __name__ == "__main__":
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Resample registered images to isotropic spacing'
    )
    parser.add_argument(
        '--csv',
        type=str,
        default=None,
        help='Path to CSV file (registered_subjects.csv or matched_subjects.csv)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/home/ubuntu/COSTA/resampled',
        help='Output directory base path'
    )
    parser.add_argument(
        '--spacing',
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        help='Target spacing in mm (default: 1.0 1.0 1.0)'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Test mode: process only 2 subjects'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-processing even if outputs exist'
    )
    
    args = parser.parse_args()
    
    # Determine CSV path
    # Priority: 1) --csv argument, 2) registered_subjects.csv, 3) matched_subjects.csv
    if args.csv:
        CSV_PATH = args.csv
    elif os.path.exists('/home/ubuntu/COSTA/registered/registered_subjects.csv'):
        CSV_PATH = '/home/ubuntu/COSTA/registered/registered_subjects.csv'
        print("Using registered_subjects.csv (post-registration)")
    else:
        CSV_PATH = '/home/ubuntu/COSTA/matched_subjects.csv'
        print("WARNING: Using original matched_subjects.csv")
        print("   Run registration.py first for proper spatial alignment!")
    
    OUTPUT_BASE = args.output
    TARGET_SPACING = tuple(args.spacing)
    
    # Load subjects
    print(f"Loading subjects from {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    
    # Handle both CSV formats
    if 'all_validated' in df.columns:
        validated_df = df[df['all_validated'] == True].copy()
    elif 'registration_complete' in df.columns:
        validated_df = df[df['registration_complete'] == True].copy()
    else:
        validated_df = df.copy()
    
    print(f"Found {len(validated_df)} subjects to process")
    
    # Test mode
    if args.test:
        validated_df = validated_df.head(2)
        print(f"TEST MODE: Processing {len(validated_df)} subjects")
    
    # Create output directory
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    
    # Track results
    successful = []
    failed = []
    skipped = 0
    
    # Process each subject
    print(f"\nResampling to {TARGET_SPACING} mm isotropic spacing...")
    print("=" * 60)
    
    for idx, row in tqdm(validated_df.iterrows(), total=len(validated_df), desc="Resampling"):
        subject_id = row['subject_id']
        subject_folder = os.path.join(OUTPUT_BASE, subject_id)
        
        # Check if already processed
        expected_outputs = [
            os.path.join(subject_folder, 'T1_resampled.nii.gz'),
            os.path.join(subject_folder, 'T2_resampled.nii.gz'),
            os.path.join(subject_folder, 'mask_resampled.nii.gz'),
        ]
        
        if not args.force and all(os.path.exists(p) for p in expected_outputs):
            tqdm.write(f"⏭️  Skipping {subject_id} (already processed)")
            skipped += 1
            successful.append({'subject_id': subject_id, 'skipped': True})
            continue
        
        try:
            # Define output paths (standardized naming)
            t1_output = os.path.join(subject_folder, 'T1_resampled.nii.gz')
            t2_output = os.path.join(subject_folder, 'T2_resampled.nii.gz')
            mask_output = os.path.join(subject_folder, 'mask_resampled.nii.gz')
            
            # Resample T1 (linear interpolation)
            t1_meta = resample_nifti(
                row['t1_path'], t1_output, TARGET_SPACING, is_label=False
            )
            
            # Resample T2 (linear interpolation)
            t2_meta = resample_nifti(
                row['t2_path'], t2_output, TARGET_SPACING, is_label=False
            )
            
            # Resample Mask (nearest-neighbor interpolation)
            mask_meta = resample_nifti(
                row['mask_path'], mask_output, TARGET_SPACING, is_label=True
            )
            
            # Validate alignment
            alignment = validate_resampled_alignment(t1_output, t2_output, mask_output)
            
            successful.append({
                'subject_id': subject_id,
                't1_shape': t1_meta['new_shape'],
                't2_shape': t2_meta['new_shape'],
                'mask_shape': mask_meta['new_shape'],
                'aligned': alignment['shapes_match'] and alignment['affines_close']
            })
            
        except Exception as e:
            failed.append({
                'subject_id': subject_id,
                'error': str(e)
            })
            tqdm.write(f"❌ Failed {subject_id}: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("RESAMPLING COMPLETE")
    print("=" * 60)
    print(f"✅ Successful: {len(successful)}/{len(validated_df)}")
    if skipped > 0:
        print(f"⏭️  Skipped: {skipped} (already processed)")
    print(f"❌ Failed: {len(failed)}/{len(validated_df)}")
    
    if failed:
        print("\nFailed subjects:")
        for f in failed:
            print(f"  - {f['subject_id']}: {f['error']}")
    
    # Check alignment
    misaligned = [s for s in successful if not s['aligned']]
    if misaligned:
        print(f"\nWARNING: {len(misaligned)} subjects have alignment issues:")
        for m in misaligned[:5]:
            print(f"  - {m['subject_id']}: T1={m['t1_shape']}, T2={m['t2_shape']}, Mask={m['mask_shape']}")
    else:
        print("\n✅ All successful subjects are properly aligned!")
    
    print(f"\nOutput saved to: {OUTPUT_BASE}")
