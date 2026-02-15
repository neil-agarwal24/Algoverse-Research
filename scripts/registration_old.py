"""
Spatial Registration Script for Brain Vessel Segmentation Pipeline
===================================================================
Registers T2 and vessel masks to T1 reference space for all subjects.

Pipeline:
1. N4 bias field correction on T1 and T2 (optionally MRA)
2. Rigid registration: T2 → T1 (6-DOF)
3. Affine registration: MRA → T1 (12-DOF)
4. Apply MRA→T1 transform to mask (nearest-neighbor)
5. Quality control checks (affine, spacing, mask bounds)

Usage:
    python scripts/registration.py                    # Run all subjects
    python scripts/registration.py --test             # Test on 2 subjects
    python scripts/registration.py --subject IXI068   # Run single subject
    python scripts/registration.py --n4-mra           # Also apply N4 to MRA

Output:
    /home/ubuntu/COSTA/registered/{subject_id}/
    ├── T1.nii.gz              # N4 corrected reference
    ├── T2_in_T1.nii.gz        # Registered T2
    ├── mask_in_T1.nii.gz      # Registered mask
    ├── MRA_in_T1.nii.gz       # Registered MRA (for QC)
    └── transforms/
        ├── T2_to_T1_0GenericAffine.mat
        ├── T2_to_T1_inverse.mat
        ├── MRA_to_T1_0GenericAffine.mat
        └── MRA_to_T1_inverse.mat

Also generates:
    /home/ubuntu/COSTA/registered/registered_subjects.csv
    (For use by downstream resampling script)

Author: Brain Vessel Segmentation Pipeline
Date: December 2024
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import ants
from tqdm import tqdm
from datetime import datetime
import json
import shutil
from scipy import ndimage


# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    'csv_path': '/home/ubuntu/COSTA/matched_subjects.csv',
    'output_base': '/home/ubuntu/COSTA/registered',
    'n4_iterations': [50, 50, 30, 20],  # Multi-resolution N4
    'n4_shrink_factor': 3,
    't2_registration_type': 'Rigid',      # 6-DOF
    'mra_registration_type': 'Affine',    # 12-DOF
    'registration_metric': 'mattes',       # Mutual Information
    'mask_interpolator': 'nearestNeighbor',
    'image_interpolator': 'linear',
    'n4_mra': False,  # Whether to apply N4 to MRA
    'affine_tolerance': 1e-3,  # Tolerance for affine comparison
    'spacing_tolerance': 1e-3,  # Tolerance for spacing comparison
    'min_mask_voxels': 1000,  # Minimum expected mask voxels
    'max_mask_voxels': 10000000,  # Maximum expected mask voxels
    'mask_retention_ratio_min': 0.3,  # Min ratio of original mask voxels to keep
    'mask_retention_ratio_max': 1.5,  # Max ratio (can increase slightly due to interpolation)
}

# Expected output files for completeness check
EXPECTED_OUTPUTS = [
    'T1.nii.gz',
    'T2_in_T1.nii.gz',
    'mask_in_T1.nii.gz',
    'MRA_in_T1.nii.gz',
    'transforms/T2_to_T1_0GenericAffine.mat',
    'transforms/MRA_to_T1_0GenericAffine.mat',
]


# =============================================================================
# Core Functions
# =============================================================================

def n4_bias_correction(image, shrink_factor=3, iterations=[50, 50, 30, 20]):
    """
    Apply N4 bias field correction to improve intensity uniformity.
    
    Args:
        image: ANTs image
        shrink_factor: Downsampling for speed (3 = 3x smaller)
        iterations: Iterations per resolution level
    
    Returns:
        Bias-corrected ANTs image
    """
    corrected = ants.n4_bias_field_correction(
        image,
        shrink_factor=shrink_factor,
        convergence={'iters': iterations, 'tol': 1e-7},
        verbose=False
    )
    return corrected


def register_rigid(fixed, moving, metric='mattes'):
    """
    Rigid registration (6-DOF: 3 rotation + 3 translation).
    
    Used for: T2 → T1 (same subject, same session)
    
    Args:
        fixed: Reference image (T1)
        moving: Image to align (T2)
        metric: Similarity metric ('mattes' = MI)
    
    Returns:
        dict with 'warped' image and full transform lists
    """
    result = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform='Rigid',
        aff_metric=metric,
        aff_sampling=32,
        aff_random_sampling_rate=0.2,
        verbose=False
    )
    
    return {
        'warped': result['warpedmovout'],
        'fwdtransforms': result['fwdtransforms'],  # Full list
        'invtransforms': result['invtransforms'],  # Full inverse list
    }


def register_affine(fixed, moving, metric='mattes'):
    """
    Affine registration (12-DOF: rotation + translation + scale + shear).
    
    Used for: MRA → T1 (different FOV, different acquisition)
    
    NOTE: ANTsPy's ants.registration() automatically performs center of mass
    initialization internally when type_of_transform is 'Affine'. This handles:
    - Sparse images like MRA (mostly black with vessel voxels)
    - Patient movement between scans
    - Different field-of-view between acquisitions
    
    Args:
        fixed: Reference image (T1)
        moving: Image to align (MRA)
        metric: Similarity metric ('mattes' = MI)
    
    Returns:
        dict with 'warped' image and full transform lists
    """
    # ANTsPy automatically handles center of mass initialization
    # (visible in verbose output: "Center of mass alignment using fixed image...")
    result = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform='Affine',
        initial_transform=None,  # Let ANTsPy handle initialization
        aff_metric=metric,
        aff_sampling=32,
        aff_random_sampling_rate=0.2,
        verbose=False
    )
    
    return {
        'warped': result['warpedmovout'],
        'fwdtransforms': result['fwdtransforms'],  # Full list
        'invtransforms': result['invtransforms'],  # Full inverse list
    }


def apply_transform_to_mask(fixed, moving_mask, transform_list):
    """
    Apply transformation to binary mask using nearest-neighbor interpolation.
    
    Args:
        fixed: Reference image (defines output grid)
        moving_mask: Mask to transform
        transform_list: List of transform files from registration
    
    Returns:
        Transformed mask (binary)
    """
    warped_mask = ants.apply_transforms(
        fixed=fixed,
        moving=moving_mask,
        transformlist=transform_list,
        interpolator='nearestNeighbor',
        verbose=False
    )
    
    # Ensure binary (0 or 1)
    warped_array = warped_mask.numpy()
    warped_array = (warped_array > 0.5).astype(np.uint8)
    
    return ants.from_numpy(
        warped_array,
        origin=warped_mask.origin,
        spacing=warped_mask.spacing,
        direction=warped_mask.direction
    )


def get_largest_connected_component(mask_array):
    """
    Extract the largest connected component from a binary mask.
    
    Args:
        mask_array: Binary numpy array
    
    Returns:
        Binary array with only the largest connected component
    """
    labeled, num_features = ndimage.label(mask_array)
    if num_features == 0:
        return mask_array
    
    # Find largest component
    component_sizes = ndimage.sum(mask_array, labeled, range(1, num_features + 1))
    largest_label = np.argmax(component_sizes) + 1
    
    return (labeled == largest_label).astype(np.uint8)


def check_orientation_compatibility(fixed, moving, name='moving'):
    """
    Check if two images have compatible orientations before registration.
    
    Verifies:
    - Direction cosines are similar (no L/R flip)
    - Determinant sign matches (same handedness)
    
    Args:
        fixed: Reference image (e.g., T1)
        moving: Image to check (e.g., MRA)
        name: Name for logging
    
    Returns:
        dict with compatibility status and warnings
    """
    result = {
        'compatible': True,
        'warnings': []
    }
    
    fixed_dir = np.array(fixed.direction).reshape(3, 3)
    moving_dir = np.array(moving.direction).reshape(3, 3)
    
    # Check determinant sign (handedness)
    fixed_det = np.linalg.det(fixed_dir)
    moving_det = np.linalg.det(moving_dir)
    
    if np.sign(fixed_det) != np.sign(moving_det):
        result['warnings'].append(
            f"{name} has opposite handedness (det={moving_det:.2f} vs fixed={fixed_det:.2f}) - possible L/R flip"
        )
        result['compatible'] = False
    
    # Check if directions are roughly aligned (allowing for 90° rotations)
    # Compute angle between corresponding axes
    for i, axis in enumerate(['X', 'Y', 'Z']):
        fixed_axis = fixed_dir[:, i]
        moving_axis = moving_dir[:, i]
        
        # Dot product gives cosine of angle
        cos_angle = np.abs(np.dot(fixed_axis, moving_axis))
        
        # If cos < 0.9, axes are more than ~25° apart
        if cos_angle < 0.9:
            result['warnings'].append(
                f"{name} {axis}-axis differs significantly from reference (cos={cos_angle:.2f})"
            )
    
    return result


def validate_registration(t1, t2_reg, mask_reg, original_mask_voxels=None):
    """
    Comprehensive quality control checks after registration.
    
    Checks:
    - Shape matching between T1 and T2
    - Affine matrix alignment (within tolerance)
    - Spacing consistency
    - Mask voxel count reasonable
    - Mask retention ratio (compared to original)
    - Mask bounding box within T1 FOV
    
    Args:
        t1: Reference T1 image (ANTs)
        t2_reg: Registered T2 image (ANTs)
        mask_reg: Registered mask (ANTs)
        original_mask_voxels: Number of voxels in original mask (for ratio check)
    
    Returns:
        dict with QC metrics and pass/fail status
    """
    qc = {
        'passed': False,
        'checks': {},
        'warnings': [],
        'errors': []
    }
    
    # --- Check 1: Shape matching ---
    shapes_match = t1.shape == t2_reg.shape
    qc['checks']['shapes_match'] = {
        'passed': shapes_match,
        't1_shape': t1.shape,
        't2_shape': t2_reg.shape,
        'mask_shape': mask_reg.shape
    }
    if not shapes_match:
        qc['errors'].append(f"Shape mismatch: T1={t1.shape}, T2={t2_reg.shape}")
    
    # --- Check 2: Affine alignment ---
    # Convert ANTs direction matrix to affine-like for comparison
    t1_spacing = np.array(t1.spacing)
    t2_spacing = np.array(t2_reg.spacing)
    mask_spacing = np.array(mask_reg.spacing)
    
    t1_origin = np.array(t1.origin)
    t2_origin = np.array(t2_reg.origin)
    mask_origin = np.array(mask_reg.origin)
    
    spacing_match_t2 = np.allclose(t1_spacing, t2_spacing, atol=CONFIG['spacing_tolerance'])
    spacing_match_mask = np.allclose(t1_spacing, mask_spacing, atol=CONFIG['spacing_tolerance'])
    origin_match_t2 = np.allclose(t1_origin, t2_origin, atol=CONFIG['affine_tolerance'])
    origin_match_mask = np.allclose(t1_origin, mask_origin, atol=CONFIG['affine_tolerance'])
    
    qc['checks']['spacing_alignment'] = {
        'passed': spacing_match_t2 and spacing_match_mask,
        't1_spacing': tuple(t1_spacing),
        't2_spacing': tuple(t2_spacing),
        'mask_spacing': tuple(mask_spacing),
        't2_match': spacing_match_t2,
        'mask_match': spacing_match_mask
    }
    
    qc['checks']['origin_alignment'] = {
        'passed': origin_match_t2 and origin_match_mask,
        't1_origin': tuple(t1_origin),
        't2_origin': tuple(t2_origin),
        'mask_origin': tuple(mask_origin),
        't2_match': origin_match_t2,
        'mask_match': origin_match_mask
    }
    
    # --- Check 2b: Direction cosines (rotation matrix) ---
    # Critical: Catches flipped or rotated images that pass spacing/origin checks
    t1_direction = np.array(t1.direction).reshape(3, 3)
    t2_direction = np.array(t2_reg.direction).reshape(3, 3)
    mask_direction = np.array(mask_reg.direction).reshape(3, 3)
    
    direction_match_t2 = np.allclose(t1_direction, t2_direction, atol=CONFIG['affine_tolerance'])
    direction_match_mask = np.allclose(t1_direction, mask_direction, atol=CONFIG['affine_tolerance'])
    
    qc['checks']['direction_alignment'] = {
        'passed': direction_match_t2 and direction_match_mask,
        't2_match': direction_match_t2,
        'mask_match': direction_match_mask,
        't1_direction': t1_direction.tolist(),
        't2_direction': t2_direction.tolist(),
        'mask_direction': mask_direction.tolist()
    }
    
    if not direction_match_t2:
        qc['warnings'].append("T2 direction cosines mismatch (possible rotation/flip)")
    if not direction_match_mask:
        qc['warnings'].append("Mask direction cosines mismatch (possible rotation/flip)")
    
    if not spacing_match_t2:
        qc['warnings'].append(f"T2 spacing mismatch: {t2_spacing} vs T1: {t1_spacing}")
    if not spacing_match_mask:
        qc['warnings'].append(f"Mask spacing mismatch: {mask_spacing} vs T1: {t1_spacing}")
    
    # --- Check 3: Mask voxel count ---
    mask_array = mask_reg.numpy()
    mask_voxels = int(np.sum(mask_array > 0))
    
    voxel_count_ok = CONFIG['min_mask_voxels'] < mask_voxels < CONFIG['max_mask_voxels']
    qc['checks']['mask_voxel_count'] = {
        'passed': voxel_count_ok,
        'count': mask_voxels,
        'min_expected': CONFIG['min_mask_voxels'],
        'max_expected': CONFIG['max_mask_voxels']
    }
    
    if mask_voxels == 0:
        qc['errors'].append("Mask is empty after registration!")
    elif not voxel_count_ok:
        qc['warnings'].append(f"Mask voxel count {mask_voxels} outside expected range")
    
    # --- Check 4: Mask retention ratio ---
    if original_mask_voxels and original_mask_voxels > 0:
        retention_ratio = mask_voxels / original_mask_voxels
        ratio_ok = CONFIG['mask_retention_ratio_min'] <= retention_ratio <= CONFIG['mask_retention_ratio_max']
        qc['checks']['mask_retention'] = {
            'passed': ratio_ok,
            'ratio': round(retention_ratio, 3),
            'original_voxels': original_mask_voxels,
            'registered_voxels': mask_voxels
        }
        if not ratio_ok:
            qc['warnings'].append(f"Mask retention ratio {retention_ratio:.2f} outside expected range")
    
    # --- Check 5: Mask bounding box within FOV ---
    if mask_voxels > 0:
        nonzero_coords = np.where(mask_array > 0)
        bbox_min = [int(np.min(c)) for c in nonzero_coords]
        bbox_max = [int(np.max(c)) for c in nonzero_coords]
        
        # Check if bbox is within image bounds (with margin)
        margin = 5  # voxels
        in_bounds = all(
            bbox_min[i] >= margin and bbox_max[i] < t1.shape[i] - margin
            for i in range(3)
        )
        
        qc['checks']['mask_in_bounds'] = {
            'passed': in_bounds,
            'bbox_min': bbox_min,
            'bbox_max': bbox_max,
            'image_shape': t1.shape
        }
        
        if not in_bounds:
            qc['warnings'].append("Mask bounding box near or outside image boundary")
    else:
        qc['checks']['mask_in_bounds'] = {'passed': False, 'reason': 'empty_mask'}
    
    # --- Check 6: Largest connected component ratio ---
    if mask_voxels > 0:
        lcc = get_largest_connected_component(mask_array)
        lcc_voxels = int(np.sum(lcc))
        lcc_ratio = lcc_voxels / mask_voxels if mask_voxels > 0 else 0
        
        # If largest component is < 50% of total, might indicate fragmentation
        connectivity_ok = lcc_ratio > 0.5
        qc['checks']['mask_connectivity'] = {
            'passed': connectivity_ok,
            'largest_component_voxels': lcc_voxels,
            'total_voxels': mask_voxels,
            'ratio': round(lcc_ratio, 3)
        }
        if not connectivity_ok:
            qc['warnings'].append(f"Mask fragmented: largest component is only {lcc_ratio:.1%} of total")
    
    # --- Overall pass/fail ---
    critical_checks = [
        qc['checks']['shapes_match']['passed'],
        qc['checks']['mask_voxel_count']['passed'],
        qc['checks'].get('mask_in_bounds', {}).get('passed', False),
    ]
    
    qc['passed'] = all(critical_checks) and len(qc['errors']) == 0
    qc['mask_nonzero_voxels'] = mask_voxels  # For backward compatibility
    
    return qc


def save_all_transforms(transform_list, output_dir, prefix):
    """
    Save all transforms from registration (handles multiple transforms).
    
    Args:
        transform_list: List of transform file paths from ANTs
        output_dir: Directory to save transforms
        prefix: Prefix for saved files (e.g., 'T2_to_T1', 'MRA_to_T1')
    
    Returns:
        List of saved transform paths
    """
    saved_paths = []
    for i, transform_path in enumerate(transform_list):
        # Get original filename
        original_name = os.path.basename(transform_path)
        # Create new name with prefix
        new_name = f"{prefix}_{original_name}"
        output_path = os.path.join(output_dir, new_name)
        shutil.copy(transform_path, output_path)
        saved_paths.append(output_path)
    return saved_paths


def check_outputs_complete(output_dir):
    """
    Check if all expected output files exist for a subject.
    
    Args:
        output_dir: Subject output directory
    
    Returns:
        tuple: (is_complete, missing_files)
    """
    missing = []
    for expected_file in EXPECTED_OUTPUTS:
        full_path = os.path.join(output_dir, expected_file)
        if not os.path.exists(full_path):
            missing.append(expected_file)
        elif os.path.getsize(full_path) == 0:
            missing.append(f"{expected_file} (empty)")
    
    return len(missing) == 0, missing


# =============================================================================
# Main Processing Function
# =============================================================================

def process_subject(subject_id, t1_path, t2_path, mra_path, mask_path, output_dir, n4_mra=False):
    """
    Full registration pipeline for one subject.
    
    Args:
        subject_id: Subject identifier
        t1_path: Path to T1 image
        t2_path: Path to T2 image
        mra_path: Path to MRA image
        mask_path: Path to vessel mask
        output_dir: Output directory for this subject
        n4_mra: Whether to apply N4 bias correction to MRA
    
    Returns:
        dict with processing results and QC metrics
    """
    result = {
        'subject_id': subject_id,
        'status': 'failed',
        'error': None,
        'qc': None,
        'warnings': []
    }
    
    try:
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        transforms_dir = os.path.join(output_dir, 'transforms')
        os.makedirs(transforms_dir, exist_ok=True)
        
        # ---------------------------------------------------------------------
        # Step 1: Load images
        # ---------------------------------------------------------------------
        t1 = ants.image_read(t1_path)
        t2 = ants.image_read(t2_path)
        mra = ants.image_read(mra_path)
        mask = ants.image_read(mask_path)
        
        # Record original mask voxel count for QC
        original_mask_voxels = int(np.sum(mask.numpy() > 0))
        
        # ---------------------------------------------------------------------
        # Step 1b: Check MRA orientation compatibility with T1
        # ---------------------------------------------------------------------
        mra_compat = check_orientation_compatibility(t1, mra, name='MRA')
        if mra_compat['warnings']:
            for w in mra_compat['warnings']:
                result['warnings'].append(f\"WARNING: {w}\")
            if not mra_compat['compatible']:
                result['warnings'].append(
                    \"MRA orientation may cause registration issues - verify results carefully\"
                )
        
        # Also check mask orientation
        mask_compat = check_orientation_compatibility(t1, mask, name='Mask')
        if mask_compat['warnings']:
            for w in mask_compat['warnings']:
                result['warnings'].append(f\"WARNING: {w}\")
        
        # ---------------------------------------------------------------------
        # Step 2: N4 Bias Field Correction
        # ---------------------------------------------------------------------
        t1_n4 = n4_bias_correction(
            t1, 
            shrink_factor=CONFIG['n4_shrink_factor'],
            iterations=CONFIG['n4_iterations']
        )
        
        t2_n4 = n4_bias_correction(
            t2,
            shrink_factor=CONFIG['n4_shrink_factor'],
            iterations=CONFIG['n4_iterations']
        )
        
        # Optionally apply N4 to MRA
        if n4_mra:
            mra_processed = n4_bias_correction(
                mra,
                shrink_factor=CONFIG['n4_shrink_factor'],
                iterations=CONFIG['n4_iterations']
            )
        else:
            mra_processed = mra
        
        # ---------------------------------------------------------------------
        # Step 3: T2 → T1 Registration (Rigid, 6-DOF)
        # ---------------------------------------------------------------------
        reg_t2 = register_rigid(
            fixed=t1_n4,
            moving=t2_n4,
            metric=CONFIG['registration_metric']
        )
        t2_in_t1 = reg_t2['warped']
        
        # Save all T2 transforms (forward and inverse)
        save_all_transforms(
            reg_t2['fwdtransforms'],
            transforms_dir,
            'T2_to_T1'
        )
        save_all_transforms(
            reg_t2['invtransforms'],
            transforms_dir,
            'T2_to_T1_inverse'
        )
        
        # ---------------------------------------------------------------------
        # Step 4: MRA → T1 Registration (Affine, 12-DOF)
        # ---------------------------------------------------------------------
        reg_mra = register_affine(
            fixed=t1_n4,
            moving=mra_processed,
            metric=CONFIG['registration_metric']
        )
        
        # Save all MRA transforms (forward and inverse)
        save_all_transforms(
            reg_mra['fwdtransforms'],
            transforms_dir,
            'MRA_to_T1'
        )
        save_all_transforms(
            reg_mra['invtransforms'],
            transforms_dir,
            'MRA_to_T1_inverse'
        )
        
        # ---------------------------------------------------------------------
        # Step 5: Apply MRA→T1 Transform to Mask (Nearest-Neighbor)
        # ---------------------------------------------------------------------
        mask_in_t1 = apply_transform_to_mask(
            fixed=t1_n4,
            moving_mask=mask,
            transform_list=reg_mra['fwdtransforms']
        )
        
        # ---------------------------------------------------------------------
        # Step 6: Quality Control
        # ---------------------------------------------------------------------
        qc = validate_registration(
            t1_n4, 
            t2_in_t1, 
            mask_in_t1,
            original_mask_voxels=original_mask_voxels
        )
        result['qc'] = qc
        result['warnings'] = qc.get('warnings', [])
        
        if not qc['passed']:
            result['status'] = 'qc_failed'
            result['error'] = '; '.join(qc.get('errors', ['QC checks failed']))
            # Still save outputs for inspection
        
        # ---------------------------------------------------------------------
        # Step 7: Save Outputs
        # ---------------------------------------------------------------------
        # T1 (N4 corrected reference)
        ants.image_write(t1_n4, os.path.join(output_dir, 'T1.nii.gz'))
        
        # T2 registered to T1
        ants.image_write(t2_in_t1, os.path.join(output_dir, 'T2_in_T1.nii.gz'))
        
        # Mask registered to T1
        ants.image_write(mask_in_t1, os.path.join(output_dir, 'mask_in_T1.nii.gz'))
        
        # MRA in T1 space for visual QC
        ants.image_write(reg_mra['warped'], os.path.join(output_dir, 'MRA_in_T1.nii.gz'))
        
        if qc['passed']:
            result['status'] = 'success'
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        import traceback
        result['traceback'] = traceback.format_exc()
    
    return result


def generate_registered_subjects_csv(output_base, original_csv_path):
    """
    Generate a CSV file pointing to registered outputs for downstream processing.
    
    This CSV can be used by the resampling script to process registered files
    instead of original files.
    
    Args:
        output_base: Base directory containing registered outputs
        original_csv_path: Path to original matched_subjects.csv
    
    Returns:
        Path to generated CSV
    """
    # Load original to get subject list and metadata
    original_df = pd.read_csv(original_csv_path)
    validated_df = original_df[original_df['all_validated'] == True].copy()
    
    registered_rows = []
    
    for _, row in validated_df.iterrows():
        subject_id = row['subject_id']
        subject_dir = os.path.join(output_base, subject_id)
        
        # Check if registration outputs exist
        t1_path = os.path.join(subject_dir, 'T1.nii.gz')
        t2_path = os.path.join(subject_dir, 'T2_in_T1.nii.gz')
        mask_path = os.path.join(subject_dir, 'mask_in_T1.nii.gz')
        
        if all(os.path.exists(p) for p in [t1_path, t2_path, mask_path]):
            registered_rows.append({
                'subject_id': subject_id,
                'site': row['site'],
                't1_path': t1_path,
                't2_path': t2_path,
                'mask_path': mask_path,
                'registration_complete': True
            })
    
    # Create DataFrame and save
    registered_df = pd.DataFrame(registered_rows)
    output_csv = os.path.join(output_base, 'registered_subjects.csv')
    registered_df.to_csv(output_csv, index=False)
    
    return output_csv, len(registered_rows)


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Spatial registration for brain vessel segmentation pipeline'
    )
    parser.add_argument(
        '--test', 
        action='store_true',
        help='Test mode: process only 2 subjects'
    )
    parser.add_argument(
        '--subject',
        type=str,
        default=None,
        help='Process single subject by ID (e.g., IXI068)'
    )
    parser.add_argument(
        '--csv',
        type=str,
        default=CONFIG['csv_path'],
        help='Path to matched_subjects.csv'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=CONFIG['output_base'],
        help='Output directory base path'
    )
    parser.add_argument(
        '--n4-mra',
        action='store_true',
        help='Apply N4 bias correction to MRA (experimental)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-processing even if outputs exist'
    )
    
    args = parser.parse_args()
    
    # Update config with args
    n4_mra = args.n4_mra
    
    # Load subjects
    print(f"Loading subjects from {args.csv}")
    df = pd.read_csv(args.csv)
    validated_df = df[df['all_validated'] == True].copy()
    print(f"Found {len(validated_df)} validated subjects")
    
    # Filter if needed
    if args.subject:
        validated_df = validated_df[validated_df['subject_id'] == args.subject]
        if len(validated_df) == 0:
            print(f"❌ Subject {args.subject} not found!")
            sys.exit(1)
        print(f"Processing single subject: {args.subject}")
    elif args.test:
        validated_df = validated_df.head(2)
        print(f"TEST MODE: Processing {len(validated_df)} subjects")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Track results
    results = []
    successful = 0
    failed = 0
    skipped = 0
    
    # Process subjects
    print("\n" + "=" * 70)
    print("SPATIAL REGISTRATION PIPELINE")
    print("=" * 70)
    print(f"Reference: T1 (N4 corrected)")
    print(f"T2 → T1: Rigid (6-DOF)")
    print(f"MRA → T1: Affine (12-DOF)")
    print(f"Mask interpolation: Nearest-neighbor")
    print(f"N4 on MRA: {'Yes' if n4_mra else 'No'}")
    print(f"Force re-process: {'Yes' if args.force else 'No'}")
    print("=" * 70 + "\n")
    
    for idx, row in tqdm(validated_df.iterrows(), total=len(validated_df), desc="Registering"):
        subject_id = row['subject_id']
        output_dir = os.path.join(args.output, subject_id)
        
        # Check if already processed (all outputs exist) unless force mode
        if not args.force and not args.subject:
            is_complete, missing = check_outputs_complete(output_dir)
            if is_complete:
                tqdm.write(f"⏭️  Skipping {subject_id} (all outputs exist)")
                skipped += 1
                successful += 1
                continue
            elif os.path.exists(output_dir) and len(missing) < len(EXPECTED_OUTPUTS):
                tqdm.write(f"WARNING: {subject_id}: Incomplete outputs, re-processing. Missing: {missing}")
        
        result = process_subject(
            subject_id=subject_id,
            t1_path=row['t1_path'],
            t2_path=row['t2_path'],
            mra_path=row['mra_path'],
            mask_path=row['mask_path'],
            output_dir=output_dir,
            n4_mra=n4_mra
        )
        
        results.append(result)
        
        if result['status'] == 'success':
            successful += 1
            warnings_str = f" (warnings: {len(result['warnings'])})" if result['warnings'] else ""
            tqdm.write(f"✅ {subject_id}: Success (mask voxels: {result['qc']['mask_nonzero_voxels']}){warnings_str}")
        elif result['status'] == 'qc_failed':
            failed += 1
            tqdm.write(f"WARNING: {subject_id}: QC Failed - {result['error']}")
        else:
            failed += 1
            tqdm.write(f"❌ {subject_id}: Error - {result['error']}")
    
    # Save results report
    report_path = os.path.join(args.output, 'registration_report.json')
    with open(report_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'config': CONFIG,
            'args': {
                'n4_mra': n4_mra,
                'force': args.force,
                'test': args.test
            },
            'summary': {
                'total': len(validated_df),
                'successful': successful,
                'failed': failed,
                'skipped': skipped
            },
            'results': results
        }, f, indent=2, default=str)
    
    # Generate registered_subjects.csv for downstream processing
    registered_csv, num_registered = generate_registered_subjects_csv(
        args.output, 
        args.csv
    )
    
    # Print summary
    print("\n" + "=" * 70)
    print("REGISTRATION COMPLETE")
    print("=" * 70)
    print(f"✅ Successful: {successful}/{len(validated_df)}")
    print(f"❌ Failed: {failed}/{len(validated_df)}")
    print(f"⏭️  Skipped (already done): {skipped}")
    print(f"\nOutput directory: {args.output}")
    print(f"Report saved to: {report_path}")
    print(f"Registered subjects CSV: {registered_csv} ({num_registered} subjects)")
    
    if failed > 0:
        print("\nWARNING: Some subjects failed. Check registration_report.json for details.")
        print("Failed subjects should be reviewed before proceeding to resampling.")
    
    # Collect warnings summary
    all_warnings = []
    for r in results:
        if r.get('warnings'):
            all_warnings.extend([(r['subject_id'], w) for w in r['warnings']])
    
    if all_warnings:
        print(f"\nWARNING: {len(all_warnings)} warnings across {len(set(w[0] for w in all_warnings))} subjects:")
        for subj, warn in all_warnings[:10]:  # Show first 10
            print(f"   - {subj}: {warn}")
        if len(all_warnings) > 10:
            print(f"   ... and {len(all_warnings) - 10} more (see report)")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("1. Review any warnings/failures in registration_report.json")
    print("2. Visually QC a few subjects (overlay T1 + mask_in_T1)")
    print("3. Run resampling on registered outputs:")
    print(f"   python scripts/resampling.py --csv {registered_csv}")
    print("=" * 70)


if __name__ == '__main__':
    main()
