"""
Spatial Registration Script for Brain Vessel Segmentation Pipeline
===================================================================
High-quality registration pipeline working in MRA space (0.47mm resolution)
with FOV cropping for clean label training.

Key Design Decisions (based on validated concerns):
1. REFERENCE SPACE: MRA native (0.47mm) - preserves vessel detail
2. REGISTRATION DIRECTION: T1→MRA, T2→T1→MRA (chain transforms)
3. NO REORIENT BEFORE REGISTRATION: Let ANTsPy handle orientation internally
4. N4 CORRECTION: On T1/T2 only (not MRA)
5. INTERPOLATION: Linear for T1/T2, NearestNeighbor for mask
6. FOV CROPPING: Use mask bounding box (not MRA) for clean labels
7. QA: Full affine/spacing/origin/direction verification

Pipeline:
1. Load images in native space (no reorientation)
2. Verify mask/MRA alignment (same grid assertion)
3. N4 bias field correction on T1 and T2
4. Register T1 → MRA (Affine, 12-DOF)
5. Register T2 → T1 (Rigid, 6-DOF) then chain to MRA
6. Compute FOV bounding box from mask
7. Crop all volumes to FOV
8. Comprehensive QA (shape + affine + spacing + origin + direction)
9. Save full and cropped outputs

Output:
    /home/ubuntu/COSTA/registered/{subject_id}/
    ├── T1_in_MRA.nii.gz           # Full T1 in MRA space
    ├── T2_in_MRA.nii.gz           # Full T2 in MRA space  
    ├── MRA.nii.gz                 # Original MRA (reference space)
    ├── mask.nii.gz                # Original mask (MRA space)
    ├── MRA_cropped.nii.gz         # Cropped to FOV ← QC / Reference Only
    ├── T1_cropped.nii.gz          # Cropped to FOV ← MODEL INPUT (ch0)
    ├── T2_cropped.nii.gz          # Cropped to FOV ← MODEL INPUT (ch1)
    ├── mask_cropped.nii.gz        # Cropped to FOV ← LABEL
    ├── bbox.json                  # Bounding box info
    ├── transforms/
    │   ├── T1_to_MRA_0GenericAffine.mat
    │   └── T2_to_T1_0GenericAffine.mat
    └── QA/
        └── metrics.json

Usage:
    python scripts/registration.py                    # Run all subjects
    python scripts/registration.py --test             # Test on 1 subject
    python scripts/registration.py --subject IXI012   # Run single subject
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


# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    'csv_path': '/home/ubuntu/COSTA/matched_subjects.csv',
    'output_base': '/home/ubuntu/COSTA/registered',
    
    # N4 bias correction settings
    'n4_iterations': [50, 50, 30, 20],
    'n4_shrink_factor': 3,
    
    # Registration settings
    't1_to_mra_type': 'Affine',       # 12-DOF for cross-modality
    't2_to_t1_type': 'Rigid',         # 6-DOF for same-subject
    'registration_metric': 'mattes',   # Mutual information
    
    # Interpolation (CRITICAL)
    'mask_interpolator': 'nearestNeighbor',  # Preserve binary labels
    'image_interpolator': 'linear',           # Smooth for continuous data
    
    # FOV cropping
    'fov_padding_voxels': 10,  # Padding around mask bbox
    
    # QA tolerances (relaxed to avoid false failures from float precision)
    'affine_tolerance': 1e-3,
    'spacing_tolerance': 1e-4,
    'origin_tolerance': 1e-2,      # Origins can vary slightly after transforms
    'direction_tolerance': 1e-3,   # Direction matrices need relaxed tolerance
    
    # Mask validation
    # NOTE: At 0.47mm isotropic, vessel masks can be large (500k-2M voxels).
    # Run --test first and check logs for observed mask_voxels to tune this.
    'min_mask_voxels': 1000,
    'max_mask_voxels': 2000000,  # Increased for high-res MRA masks
    
    # Mask retention bounds (for slab-MRA, may need adjustment)
    'min_mask_retention': 0.3,     # Lower bound - too much loss indicates problem
    'max_mask_retention': 2.0,     # Upper bound - should be ~1.0 normally
}


# =============================================================================
# Core Functions
# =============================================================================

def verify_mask_mra_alignment(mra, mask):
    """
    CRITICAL: Verify mask and MRA are on the same grid.
    
    COSTA masks were generated from MRA, so they MUST have identical:
    - Shape
    - Affine (spacing + origin + direction)
    
    Args:
        mra: ANTs MRA image
        mask: ANTs mask image
    
    Returns:
        dict with verification results
    
    Raises:
        ValueError if alignment check fails
    """
    result = {
        'shapes_match': mra.shape == mask.shape,
        'spacing_match': np.allclose(mra.spacing, mask.spacing, atol=1e-5),
        'origin_match': np.allclose(mra.origin, mask.origin, atol=1e-3),
        'direction_match': np.allclose(mra.direction, mask.direction, atol=1e-5),
    }
    
    result['all_match'] = all(result.values())
    
    if not result['all_match']:
        error_msg = "Mask/MRA alignment check failed:\n"
        error_msg += f"  Shape: MRA={mra.shape}, Mask={mask.shape} ({'OK' if result['shapes_match'] else 'FAIL'})\n"
        error_msg += f"  Spacing: MRA={mra.spacing}, Mask={mask.spacing} ({'OK' if result['spacing_match'] else 'FAIL'})\n"
        error_msg += f"  Origin: MRA={mra.origin}, Mask={mask.origin} ({'OK' if result['origin_match'] else 'FAIL'})\n"
        error_msg += f"  Direction: ({'OK' if result['direction_match'] else 'FAIL'})\n"
        if not result['direction_match']:
            error_msg += f"    MRA direction: {tuple(np.round(mra.direction, 4))}\n"
            error_msg += f"    Mask direction: {tuple(np.round(mask.direction, 4))}\n"
        raise ValueError(error_msg)
    
    return result


def n4_bias_correction(image, shrink_factor=3, iterations=[50, 50, 30, 20]):
    """
    Apply N4 bias field correction.
    
    Applied ONLY to T1/T2 (not MRA) - improves registration quality.
    Done BEFORE registration, not after.
    
    Note: Clips negative values to 0 before N4 (can cause NaN otherwise).
    """
    # Safety: clip negative values (rare in MRI but possible from noise/processing)
    img_data = image.numpy()
    if np.any(img_data < 0):
        img_data = np.clip(img_data, 0, None)
        image = ants.from_numpy(
            img_data.astype(np.float32),
            origin=image.origin,
            spacing=image.spacing,
            direction=image.direction
        )
    
    corrected = ants.n4_bias_field_correction(
        image,
        shrink_factor=shrink_factor,
        convergence={'iters': iterations, 'tol': 1e-7},
        verbose=False
    )
    return corrected


def verify_orientation_compatibility(img1, img2, name1='img1', name2='img2'):
    """
    Check that two images have compatible orientations.
    
    Detects potential left/right flips or other orientation mismatches
    that could cause silent registration failures.
    
    Direction cosine matrices store axis vectors in COLUMNS:
    - Column 0 = X-axis direction in world space
    - Column 1 = Y-axis direction in world space
    - Column 2 = Z-axis direction in world space
    
    Args:
        img1, img2: ANTs images to compare
        name1, name2: Names for error messages
    
    Returns:
        dict with orientation info and compatibility status
    """
    dir1 = np.array(img1.direction).reshape(3, 3)
    dir2 = np.array(img2.direction).reshape(3, 3)
    
    # Compare COLUMNS (axis vectors), not rows
    # Check if orientations are approximately the same or opposite
    # (ANTsPy can handle 180° rotations but not arbitrary mismatches)
    dot_products = [np.abs(np.dot(dir1[:, i], dir2[:, i])) for i in range(3)]
    
    result = {
        'direction_1': tuple(img1.direction),
        'direction_2': tuple(img2.direction),
        'axis_alignment': dot_products,  # [X-axis, Y-axis, Z-axis] alignment scores
        'compatible': all(dp > 0.9 for dp in dot_products),  # Allow small rotations
    }
    
    if not result['compatible']:
        result['warning'] = f"{name1} and {name2} have potentially incompatible orientations"
        # Identify which axes are misaligned
        misaligned = [['X', 'Y', 'Z'][i] for i, dp in enumerate(dot_products) if dp <= 0.9]
        result['misaligned_axes'] = misaligned
    
    return result


def register_to_mra(fixed_mra, moving, transform_type='Affine', metric='mattes'):
    """
    Register image TO MRA space.
    
    MRA is the FIXED image (reference).
    Moving image (T1) is transformed to match MRA grid.
    
    ANTsPy's registration() uses multi-resolution optimization with
    reasonable default initialization. For same-subject T1/MRA registration,
    this should work well even with partial FOV MRA slabs.
    
    Args:
        fixed_mra: MRA image (reference, stays fixed)
        moving: Image to register (T1 or T2)
        transform_type: 'Affine' for T1→MRA, 'Rigid' for T2→T1
        metric: 'mattes' = mutual information (cross-modality)
    
    Returns:
        dict with warped image and transforms
    """
    # Note: ANTsPy's registration() does reasonable initialization by default.
    # For severe misalignment, consider using affine_initializer() first,
    # but for same-subject T1/MRA registration, default should work.
    
    result = ants.registration(
        fixed=fixed_mra,
        moving=moving,
        type_of_transform=transform_type,
        aff_metric=metric,
        aff_sampling=32,
        aff_random_sampling_rate=0.2,
        verbose=False
    )
    
    return {
        'warped': result['warpedmovout'],
        'fwdtransforms': result['fwdtransforms'],
        'invtransforms': result['invtransforms'],
    }


def apply_transforms_to_image(fixed, moving, transform_list, interpolator='linear'):
    """
    Apply transforms to an image using PULL semantics.
    
    IMPORTANT - Transform Order (Pull Semantics):
    ANTsPy uses PULL semantics: for each output voxel in `fixed`, it asks
    "where did this come from in `moving`?" This means:
    - Transforms are applied in REVERSE order of how they were computed
    - If you computed A→B then B→C, apply_transforms needs [C→B, B→A]
    - ANTsPy's registration() returns transforms in the correct order for apply_transforms
    
    DO NOT "fix" the transform order without understanding pull vs push semantics!
    
    Args:
        fixed: Reference image (defines output grid)
        moving: Image to transform
        transform_list: List of transform files (in pull order, as returned by registration)
        interpolator: 'linear' for images, 'nearestNeighbor' for masks
    
    Returns:
        Transformed ANTs image
    """
    warped = ants.apply_transforms(
        fixed=fixed,
        moving=moving,
        transformlist=transform_list,
        interpolator=interpolator,
        verbose=False
    )
    return warped


def compute_mask_fov_bbox(mask, padding=10, adaptive_edge_margin=5):
    """
    Compute bounding box from mask nonzero region.
    
    Use MASK (not MRA) because:
    - MRA has signal throughout (tissue, noise)
    - Mask defines exact region where we have valid labels
    
    Includes edge detection: if mask voxels touch the image boundary,
    adds extra margin to prevent clipping artifacts.
    
    Args:
        mask: ANTs mask image
        padding: Voxels to add around bbox
        adaptive_edge_margin: Extra padding if mask touches edge
    
    Returns:
        dict with bbox coordinates and metadata (includes edge warnings)
    """
    mask_data = mask.numpy()
    
    # Find nonzero voxels
    nonzero = np.where(mask_data > 0)
    
    if len(nonzero[0]) == 0:
        raise ValueError("Mask is empty - cannot compute FOV bbox")
    
    # Check if mask touches image boundaries (potential clipping)
    edge_warnings = []
    actual_padding = [padding, padding, padding]  # [x, y, z]
    
    for axis, (coords, dim_size, axis_name) in enumerate([
        (nonzero[0], mask_data.shape[0], 'X'),
        (nonzero[1], mask_data.shape[1], 'Y'),
        (nonzero[2], mask_data.shape[2], 'Z'),
    ]):
        if coords.min() <= 1:  # Touches start
            edge_warnings.append(f"{axis_name}-min (mask at edge)")
            actual_padding[axis] = max(actual_padding[axis], padding + adaptive_edge_margin)
        if coords.max() >= dim_size - 2:  # Touches end
            edge_warnings.append(f"{axis_name}-max (mask at edge)")
            actual_padding[axis] = max(actual_padding[axis], padding + adaptive_edge_margin)
    
    # Get bounds with potentially adaptive padding
    bbox = {
        'x_min': int(max(0, nonzero[0].min() - actual_padding[0])),
        'x_max': int(min(mask_data.shape[0], nonzero[0].max() + actual_padding[0] + 1)),
        'y_min': int(max(0, nonzero[1].min() - actual_padding[1])),
        'y_max': int(min(mask_data.shape[1], nonzero[1].max() + actual_padding[1] + 1)),
        'z_min': int(max(0, nonzero[2].min() - actual_padding[2])),
        'z_max': int(min(mask_data.shape[2], nonzero[2].max() + actual_padding[2] + 1)),
    }
    
    bbox['shape'] = (
        bbox['x_max'] - bbox['x_min'],
        bbox['y_max'] - bbox['y_min'],
        bbox['z_max'] - bbox['z_min'],
    )
    
    # Physical size
    spacing = np.array(mask.spacing)
    bbox['physical_size_mm'] = tuple(np.array(bbox['shape']) * spacing)
    
    # Original shape for reference
    bbox['original_shape'] = mask_data.shape
    bbox['padding_requested'] = padding
    bbox['padding_used'] = actual_padding
    bbox['edge_warnings'] = edge_warnings
    bbox['mask_touches_boundary'] = len(edge_warnings) > 0
    
    # Track mask voxels before cropping (for QC)
    bbox['mask_voxels_before_crop'] = int(np.sum(mask_data > 0))
    
    return bbox


def crop_to_bbox(image, bbox):
    """
    Crop ANTs image to bounding box.
    
    Correctly updates origin to maintain world coordinates.
    
    Args:
        image: ANTs image to crop
        bbox: Bounding box dict from compute_mask_fov_bbox
    
    Returns:
        Cropped ANTs image with correct header
    """
    data = image.numpy()
    
    # Extract region
    cropped_data = data[
        bbox['x_min']:bbox['x_max'],
        bbox['y_min']:bbox['y_max'],
        bbox['z_min']:bbox['z_max']
    ]
    
    # Compute new origin
    # The new origin is the world coordinate of the first voxel in cropped image
    spacing = np.array(image.spacing)
    direction = np.array(image.direction).reshape(3, 3)
    old_origin = np.array(image.origin)
    
    # Offset in voxel space
    voxel_offset = np.array([bbox['x_min'], bbox['y_min'], bbox['z_min']])
    
    # Convert to world offset (direction * spacing * offset)
    world_offset = direction @ (spacing * voxel_offset)
    
    new_origin = old_origin + world_offset
    
    # Create new image
    cropped_img = ants.from_numpy(
        cropped_data.astype(np.float32),
        origin=tuple(new_origin),
        spacing=image.spacing,
        direction=image.direction
    )
    
    return cropped_img


def verify_geometry_match(images_dict, spacing_tol=None, origin_tol=None, direction_tol=None):
    """
    Comprehensive geometry verification with configurable tolerances.
    
    Checks that ALL images have IDENTICAL:
    - Shape (exact match required)
    - Spacing  
    - Origin
    - Direction
    
    If these don't match, overlay will be wrong even if shapes match.
    
    Args:
        images_dict: Dict of {name: ants_image}
        spacing_tol: Tolerance for spacing (default from CONFIG)
        origin_tol: Tolerance for origin (default from CONFIG)
        direction_tol: Tolerance for direction (default from CONFIG)
    
    Returns:
        dict with verification results
    """
    # Use config defaults if not specified
    spacing_tol = spacing_tol or CONFIG.get('spacing_tolerance', 1e-4)
    origin_tol = origin_tol or CONFIG.get('origin_tolerance', 1e-2)
    direction_tol = direction_tol or CONFIG.get('direction_tolerance', 1e-3)
    
    names = list(images_dict.keys())
    reference = images_dict[names[0]]
    
    result = {
        'all_match': True,
        'reference': names[0],
        'checks': {},
        'tolerances_used': {
            'spacing': spacing_tol,
            'origin': origin_tol,
            'direction': direction_tol,
        }
    }
    
    for name in names[1:]:
        img = images_dict[name]
        checks = {
            'shape': reference.shape == img.shape,
            'spacing': np.allclose(reference.spacing, img.spacing, atol=spacing_tol),
            'origin': np.allclose(reference.origin, img.origin, atol=origin_tol),
            'direction': np.allclose(reference.direction, img.direction, atol=direction_tol),
        }
        checks['all'] = all(checks.values())
        result['checks'][name] = checks
        
        if not checks['all']:
            result['all_match'] = False
            # Add details on what failed
            if not checks['shape']:
                result.setdefault('failures', []).append(f"{name}: shape {img.shape} != {reference.shape}")
            if not checks['origin']:
                origin_diff = np.abs(np.array(reference.origin) - np.array(img.origin)).max()
                result.setdefault('failures', []).append(f"{name}: origin diff {origin_diff:.6f} > {origin_tol}")
    
    # Add detailed info
    result['geometry'] = {
        'shape': reference.shape,
        'spacing': tuple(reference.spacing),
        'origin': tuple(reference.origin),
        'direction': tuple(reference.direction),
    }
    
    return result


def validate_mask_binary(mask):
    """
    Ensure mask is binary (0 and 1 only).
    
    After nearest-neighbor interpolation, mask should remain binary.
    This catches any interpolation errors.
    """
    data = mask.numpy()
    unique = np.unique(data)
    
    # Allow small floating point errors
    is_binary = all(np.isclose(v, 0) or np.isclose(v, 1) for v in unique)
    
    if not is_binary:
        # Force to binary
        data = (data > 0.5).astype(np.float32)
        mask = ants.from_numpy(
            data,
            origin=mask.origin,
            spacing=mask.spacing,
            direction=mask.direction
        )
    
    return mask, is_binary


def compute_qa_metrics(t1, t2, mask, bbox, original_mask_voxels, geometry_check=None):
    """
    Comprehensive QA metrics.
    
    Args:
        t1, t2, mask: Cropped images
        bbox: Bounding box info
        original_mask_voxels: Mask voxel count before processing
        geometry_check: Result from verify_geometry_match (CRITICAL for QA)
    
    Returns dict suitable for JSON serialization.
    """
    mask_data = mask.numpy()
    t1_data = t1.numpy()
    
    mask_voxels = int(np.sum(mask_data > 0))
    
    # Mask statistics
    qa = {
        'geometry': {
            'shape': t1.shape,
            'spacing': tuple(np.round(t1.spacing, 5)),
            'origin': tuple(np.round(t1.origin, 3)),
            'voxel_volume_mm3': float(np.prod(t1.spacing)),
        },
        'mask': {
            'voxel_count': mask_voxels,
            'volume_ml': float(mask_voxels * np.prod(t1.spacing) / 1000),
            'original_voxels': original_mask_voxels,
            'retention_ratio': float(mask_voxels / original_mask_voxels) if original_mask_voxels > 0 else 0,
        },
        'bbox': {
            'shape': bbox['shape'],
            'physical_size_mm': bbox['physical_size_mm'],
            'padding': bbox['padding_used'],
        },
        'intensity': {
            't1_at_mask_mean': float(np.mean(t1_data[mask_data > 0])) if mask_voxels > 0 else 0,
            't1_at_background_mean': float(np.mean(t1_data[mask_data == 0])),
            'mask_in_tissue': bool(np.mean(t1_data[mask_data > 0]) > np.mean(t1_data[mask_data == 0]) * 0.5) if mask_voxels > 0 else False,
        },
    }
    
    # Pass/fail checks (using configurable bounds)
    min_retention = CONFIG.get('min_mask_retention', 0.3)
    max_retention = CONFIG.get('max_mask_retention', 2.0)
    
    qa['checks'] = {
        'mask_not_empty': mask_voxels > CONFIG['min_mask_voxels'],
        'mask_reasonable_size': mask_voxels < CONFIG['max_mask_voxels'],
        'mask_in_tissue': qa['intensity']['mask_in_tissue'],
        'retention_reasonable': min_retention < qa['mask']['retention_ratio'] < max_retention,
        # CRITICAL: Geometry must match for valid training data
        'geometry_aligned': geometry_check['all_match'] if geometry_check else True,
    }
    
    # Note about mask retention for slab-MRA:
    # If MRA is a thin slab, retention should be ~1.0 (mask doesn't change)
    # If retention << 1.0, mask was clipped (problem)
    # If retention >> 1.0, something weird happened (problem)
    qa['retention_bounds'] = {'min': min_retention, 'max': max_retention}
    
    # Track bbox edge issues separately (warning, not failure)
    qa['bbox_edge_issues'] = bbox.get('edge_warnings', [])
    qa['mask_voxels_before_crop'] = bbox.get('mask_voxels_before_crop', original_mask_voxels)
    qa['mask_voxels_after_crop'] = mask_voxels
    
    qa['passed'] = all(qa['checks'].values())
    
    return qa


def save_transforms(transform_list, output_dir, prefix):
    """Save transform files with descriptive names."""
    saved = []
    for i, tfm_path in enumerate(transform_list):
        orig_name = os.path.basename(tfm_path)
        new_name = f"{prefix}_{orig_name}"
        out_path = os.path.join(output_dir, new_name)
        shutil.copy(tfm_path, out_path)
        saved.append(out_path)
    return saved


# =============================================================================
# Main Processing Function
# =============================================================================

def process_subject(subject_id, t1_path, t2_path, mra_path, mask_path, output_dir):
    """
    Full registration pipeline for one subject.
    
    Pipeline:
    1. Load images (native space, no reorientation)
    2. Verify mask/MRA alignment
    3. N4 correction on T1/T2
    4. Register T1 → MRA space (Affine)
    5. Register T2 → T1 (Rigid), then apply to MRA space
    6. Compute FOV bbox from mask
    7. Crop all to FOV
    8. QA verification
    9. Save outputs
    """
    result = {
        'subject_id': subject_id,
        'status': 'failed',
        'error': None,
        'warnings': [],
        'qa': None,
    }
    
    try:
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        transforms_dir = os.path.join(output_dir, 'transforms')
        os.makedirs(transforms_dir, exist_ok=True)
        qa_dir = os.path.join(output_dir, 'QA')
        os.makedirs(qa_dir, exist_ok=True)
        
        # -----------------------------------------------------------------
        # Step 1: Load images in NATIVE space (no reorientation)
        # -----------------------------------------------------------------
        t1_native = ants.image_read(t1_path)
        t2_native = ants.image_read(t2_path)
        mra = ants.image_read(mra_path)
        mask = ants.image_read(mask_path)
        
        # Record original mask voxels for QA
        original_mask_voxels = int(np.sum(mask.numpy() > 0))
        
        # -----------------------------------------------------------------
        # Step 2: Verify mask/MRA alignment (CRITICAL)
        # -----------------------------------------------------------------
        try:
            verify_mask_mra_alignment(mra, mask)
        except ValueError as e:
            result['error'] = str(e)
            return result
        
        # -----------------------------------------------------------------
        # Step 2b: Check T2 orientation compatibility with T1/MRA
        # (Detects potential left/right flips)
        # -----------------------------------------------------------------
        t2_vs_mra = verify_orientation_compatibility(t2_native, mra, 'T2', 'MRA')
        t2_vs_t1 = verify_orientation_compatibility(t2_native, t1_native, 'T2', 'T1')
        
        if not t2_vs_mra['compatible'] or not t2_vs_t1['compatible']:
            result['warnings'].append(f"T2 orientation warning: T2-MRA={t2_vs_mra}, T2-T1={t2_vs_t1}")
            # Don't fail - ANTsPy can usually handle it, but log the warning
        
        result['orientation_checks'] = {
            't2_vs_mra': t2_vs_mra,
            't2_vs_t1': t2_vs_t1,
        }
        
        # -----------------------------------------------------------------
        # Step 3: N4 bias correction on T1/T2 only
        # (Improves registration, don't do on MRA)
        # -----------------------------------------------------------------
        t1_n4 = n4_bias_correction(
            t1_native,
            shrink_factor=CONFIG['n4_shrink_factor'],
            iterations=CONFIG['n4_iterations']
        )
        
        t2_n4 = n4_bias_correction(
            t2_native,
            shrink_factor=CONFIG['n4_shrink_factor'],
            iterations=CONFIG['n4_iterations']
        )
        
        # -----------------------------------------------------------------
        # Step 4: Register T1 → MRA (Affine)
        # MRA is FIXED (reference), T1 is MOVING
        # -----------------------------------------------------------------
        reg_t1_to_mra = register_to_mra(
            fixed_mra=mra,
            moving=t1_n4,
            transform_type=CONFIG['t1_to_mra_type'],
            metric=CONFIG['registration_metric']
        )
        t1_in_mra = reg_t1_to_mra['warped']
        
        # Save T1→MRA transforms
        save_transforms(
            reg_t1_to_mra['fwdtransforms'],
            transforms_dir,
            'T1_to_MRA'
        )
        
        # -----------------------------------------------------------------
        # Step 5: Register T2 → T1 (Rigid), then chain to MRA
        # Two-step approach is more robust than T2→MRA directly
        # -----------------------------------------------------------------
        # Step 5a: T2 → T1 (same subject, easy registration)
        reg_t2_to_t1 = register_to_mra(
            fixed_mra=t1_n4,  # T1 is "fixed" here
            moving=t2_n4,
            transform_type=CONFIG['t2_to_t1_type'],  # Rigid
            metric=CONFIG['registration_metric']
        )
        
        # Save T2→T1 transforms
        save_transforms(
            reg_t2_to_t1['fwdtransforms'],
            transforms_dir,
            'T2_to_T1'
        )
        
        # Step 5b: Apply chained transforms: T2 → T1 → MRA
        # PULL SEMANTICS: ANTsPy asks "where did this output voxel come from?"
        # so transforms are applied in REVERSE conceptual order.
        # We want T2 → T1 → MRA, so list is [T1→MRA, T2→T1] (last computed first in list)
        # See apply_transforms_to_image() docstring for detailed explanation.
        combined_transforms = reg_t1_to_mra['fwdtransforms'] + reg_t2_to_t1['fwdtransforms']
        
        t2_in_mra = apply_transforms_to_image(
            fixed=mra,
            moving=t2_n4,
            transform_list=combined_transforms,
            interpolator=CONFIG['image_interpolator']
        )
        
        # -----------------------------------------------------------------
        # Step 6: Compute FOV bounding box from MASK
        # (not MRA - mask defines valid label region)
        # -----------------------------------------------------------------
        bbox = compute_mask_fov_bbox(
            mask,
            padding=CONFIG['fov_padding_voxels']
        )
        
        # -----------------------------------------------------------------
        # Step 7: Crop all volumes to FOV (INCLUDING MRA for QC)
        # -----------------------------------------------------------------
        t1_cropped = crop_to_bbox(t1_in_mra, bbox)
        t2_cropped = crop_to_bbox(t2_in_mra, bbox)
        mask_cropped = crop_to_bbox(mask, bbox)
        mra_cropped = crop_to_bbox(mra, bbox)  # For QC visualization only (not model input)
        
        # Ensure mask remains binary after any operations
        mask_cropped, was_binary = validate_mask_binary(mask_cropped)
        if not was_binary:
            result['warnings'].append("Mask required binarization after cropping")
        
        # -----------------------------------------------------------------
        # Step 8: Verify geometry match (CRITICAL) - ALL 4 volumes
        # -----------------------------------------------------------------
        geometry_check = verify_geometry_match({
            'MRA_cropped': mra_cropped,   # Reference
            'T1_cropped': t1_cropped,
            'T2_cropped': t2_cropped,
            'mask_cropped': mask_cropped,
        })
        
        if not geometry_check['all_match']:
            result['warnings'].append(f"Geometry mismatch detected: {geometry_check['checks']}")
        
        # -----------------------------------------------------------------
        # Step 9: Compute QA metrics (INCLUDES geometry check!)
        # -----------------------------------------------------------------
        qa = compute_qa_metrics(
            t1_cropped, t2_cropped, mask_cropped,
            bbox, original_mask_voxels,
            geometry_check=geometry_check  # CRITICAL: Pass geometry check result
        )
        qa['geometry_verification'] = geometry_check
        result['qa'] = qa
        
        # Log bbox edge warnings if any
        if bbox.get('edge_warnings'):
            result['warnings'].append(f"Mask touches image boundary: {bbox['edge_warnings']}")
        
        # -----------------------------------------------------------------
        # Step 10: Save outputs
        # -----------------------------------------------------------------
        # Full resolution in MRA space
        ants.image_write(t1_in_mra, os.path.join(output_dir, 'T1_in_MRA.nii.gz'))
        ants.image_write(t2_in_mra, os.path.join(output_dir, 'T2_in_MRA.nii.gz'))
        ants.image_write(mra, os.path.join(output_dir, 'MRA.nii.gz'))
        ants.image_write(mask, os.path.join(output_dir, 'mask.nii.gz'))
        
        # Cropped to FOV (FOR TRAINING)
        # NOTE: For anat2vessels model, inputs are T1/T2, label is mask
        #       MRA_cropped is saved for QC/visual verification only
        ants.image_write(mra_cropped, os.path.join(output_dir, 'MRA_cropped.nii.gz'))  # QC reference (not model input)
        ants.image_write(t1_cropped, os.path.join(output_dir, 'T1_cropped.nii.gz'))   # MODEL INPUT ch0
        ants.image_write(t2_cropped, os.path.join(output_dir, 'T2_cropped.nii.gz'))   # MODEL INPUT ch1  
        ants.image_write(mask_cropped, os.path.join(output_dir, 'mask_cropped.nii.gz'))  # LABEL
        
        # Save bounding box info
        with open(os.path.join(output_dir, 'bbox.json'), 'w') as f:
            json.dump(bbox, f, indent=2, default=str)
        
        # Save QA metrics
        with open(os.path.join(qa_dir, 'metrics.json'), 'w') as f:
            json.dump(qa, f, indent=2, default=str)
        
        # -----------------------------------------------------------------
        # Determine final status
        # -----------------------------------------------------------------
        if qa['passed']:
            result['status'] = 'success'
        else:
            result['status'] = 'qa_warning'
            failed_checks = [k for k, v in qa['checks'].items() if not v]
            result['warnings'].append(f"QA checks failed: {failed_checks}")
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        import traceback
        result['traceback'] = traceback.format_exc()
    
    return result


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='High-quality spatial registration for brain vessel segmentation'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Test mode: process only 1 subject'
    )
    parser.add_argument(
        '--subject',
        type=str,
        default=None,
        help='Process single subject by ID (e.g., IXI012-Guys-0012)'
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
        '--force',
        action='store_true',
        help='Force re-processing even if outputs exist'
    )
    parser.add_argument(
        '--padding',
        type=int,
        default=CONFIG['fov_padding_voxels'],
        help='FOV padding in voxels (default: 10)'
    )
    
    args = parser.parse_args()
    CONFIG['fov_padding_voxels'] = args.padding
    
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
        validated_df = validated_df.head(1)
        print(f"TEST MODE: Processing {len(validated_df)} subject(s)")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Track results
    results = []
    successful = 0
    failed = 0
    skipped = 0
    
    # Print pipeline info
    print("\n" + "=" * 70)
    print("HIGH-QUALITY SPATIAL REGISTRATION PIPELINE")
    print("=" * 70)
    print(f"Reference space: MRA native (0.47mm resolution)")
    print(f"T1 → MRA: {CONFIG['t1_to_mra_type']} registration")
    print(f"T2 → T1 → MRA: {CONFIG['t2_to_t1_type']} + chain")
    print(f"Image interpolation: {CONFIG['image_interpolator']}")
    print(f"Mask interpolation: {CONFIG['mask_interpolator']}")
    print(f"FOV padding: {CONFIG['fov_padding_voxels']} voxels")
    print(f"Force re-process: {'Yes' if args.force else 'No'}")
    print("=" * 70)
    print("\nKEY DESIGN FEATURES:")
    print("• No reorientation before registration (ANTsPy handles it)")
    print("• N4 on T1/T2 only (not MRA)")
    print("• FOV bbox from mask (not MRA) for clean labels")
    print("• Full affine/spacing/origin/direction QA verification")
    print("=" * 70 + "\n")
    
    # Expected output files for skip check
    expected_outputs = [
        'MRA_cropped.nii.gz',  # QC reference (not model input)
        'T1_cropped.nii.gz',   # MODEL INPUT ch0
        'T2_cropped.nii.gz',   # MODEL INPUT ch1
        'mask_cropped.nii.gz', # LABEL
        'bbox.json',
        'QA/metrics.json',  # Must have QA metrics to verify success
    ]
    
    def check_prior_qc_status(subject_dir):
        """Check if a previously processed subject passed QC."""
        metrics_path = os.path.join(subject_dir, 'QA', 'metrics.json')
        if not os.path.exists(metrics_path):
            return None  # No QA info
        try:
            with open(metrics_path, 'r') as f:
                qa = json.load(f)
            return qa.get('passed', False)
        except:
            return None
    
    # Process subjects
    for idx, row in tqdm(validated_df.iterrows(), total=len(validated_df), desc="Registering"):
        subject_id = row['subject_id']
        output_dir = os.path.join(args.output, subject_id)
        
        # Check if already processed WITH valid QC
        if not args.force and not args.subject:
            all_exist = all(
                os.path.exists(os.path.join(output_dir, f))
                for f in expected_outputs
            )
            if all_exist:
                prior_qc = check_prior_qc_status(output_dir)
                if prior_qc is True:
                    tqdm.write(f"⏭️  {subject_id}: Skipping (outputs exist + QC passed)")
                    skipped += 1
                    successful += 1
                    continue
                elif prior_qc is False:
                    tqdm.write(f"🔄 {subject_id}: Re-processing (prior QC failed)")
                    # Fall through to re-process
                else:
                    tqdm.write(f"🔄 {subject_id}: Re-processing (no prior QC status)")
                    # Fall through to re-process
        
        # Process
        result = process_subject(
            subject_id=subject_id,
            t1_path=row['t1_path'],
            t2_path=row['t2_path'],
            mra_path=row['mra_path'],
            mask_path=row['mask_path'],
            output_dir=output_dir
        )
        
        results.append(result)
        
        # Report
        if result['status'] == 'success':
            successful += 1
            qa = result['qa']
            tqdm.write(
                f"✅ {subject_id}: Success | "
                f"Mask: {qa['mask']['voxel_count']:,} voxels ({qa['mask']['volume_ml']:.1f} mL) | "
                f"Shape: {qa['geometry']['shape']}"
            )
        elif result['status'] == 'qa_warning':
            successful += 1  # Still usable, just with warnings
            tqdm.write(f"WARNING: {subject_id}: Success with warnings - {result['warnings']}")
        else:
            failed += 1
            tqdm.write(f"❌ {subject_id}: {result['status']} - {result['error']}")
    
    # Skip global summary files when processing single subject (parallel mode)
    # This prevents file clobbering when multiple workers write simultaneously
    if args.subject:
        print(f"\n✅ Single subject {args.subject} complete")
        print(f"   Output: {os.path.join(args.output, args.subject)}")
        return
    
    # Save report (only in batch mode)
    report_path = os.path.join(args.output, 'registration_report.json')
    with open(report_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'config': CONFIG,
            'summary': {
                'total': len(validated_df),
                'successful': successful,
                'failed': failed,
                'skipped': skipped,
            },
            'results': results
        }, f, indent=2, default=str)
    
    # Generate registered subjects CSV - ONLY include subjects with passing QC
    registered_rows = []
    qc_status_summary = {'success': 0, 'qa_warning': 0, 'failed': 0, 'no_qc': 0}
    
    for _, row in validated_df.iterrows():
        subject_id = row['subject_id']
        subject_dir = os.path.join(args.output, subject_id)
        metrics_path = os.path.join(subject_dir, 'QA', 'metrics.json')
        
        # Check if outputs exist
        if not os.path.exists(os.path.join(subject_dir, 'MRA_cropped.nii.gz')):
            continue
        
        # Check QC status from metrics file (read once)
        qc_status = 'no_qc'
        qc_passed = False
        geometry_ok = False  # PESSIMISTIC: If we can't verify alignment, exclude subject
        
        if os.path.exists(metrics_path):
            try:
                with open(metrics_path, 'r') as f:
                    qa = json.load(f)
                qc_passed = qa.get('passed', False)
                qc_status = 'success' if qc_passed else 'qa_warning'
                geometry_ok = qa.get('checks', {}).get('geometry_aligned', False)  # PESSIMISTIC default
            except:
                qc_status = 'no_qc'
        
        qc_status_summary[qc_status] += 1
        
        # Include only if: (success) OR (warning but geometry OK)
        # Geometry failures are NEVER included - they produce invalid training data
        if qc_status == 'success' or (qc_status == 'qa_warning' and geometry_ok):
            registered_rows.append({
                'subject_id': subject_id,
                'site': row['site'],
                'mra_path': os.path.join(subject_dir, 'MRA_cropped.nii.gz'),
                't1_path': os.path.join(subject_dir, 'T1_cropped.nii.gz'),
                't2_path': os.path.join(subject_dir, 'T2_cropped.nii.gz'),
                'mask_path': os.path.join(subject_dir, 'mask_cropped.nii.gz'),
                'qc_status': qc_status,
                'qc_passed': qc_passed,
                'geometry_aligned': geometry_ok,
            })
        else:
            qc_status_summary['failed'] += 1
            continue  # Skip subjects with geometry failures
    
    registered_csv = os.path.join(args.output, 'registered_subjects.csv')
    pd.DataFrame(registered_rows).to_csv(registered_csv, index=False)
    
    # Print summary
    print("\n" + "=" * 70)
    print("REGISTRATION COMPLETE")
    print("=" * 70)
    print(f"✅ Successful: {successful}/{len(validated_df)}")
    print(f"❌ Failed: {failed}/{len(validated_df)}")
    print(f"⏭️  Skipped: {skipped}")
    print(f"\nQC Status Summary:")
    print(f"  ✅ Passed QC: {qc_status_summary['success']}")
    print(f"  WARNING: QC warnings: {qc_status_summary['qa_warning']}")
    print(f"  ❌ No QC data: {qc_status_summary['no_qc']}")
    print(f"\nOutputs: {args.output}")
    print(f"Report: {report_path}")
    print(f"Registered CSV: {registered_csv} ({len(registered_rows)} subjects with valid QC)")
    
    if successful > 0:
        # Show sample output info
        sample_dir = os.path.join(args.output, registered_rows[0]['subject_id']) if registered_rows else None
        if sample_dir and os.path.exists(sample_dir):
            print(f"\nSample output structure ({registered_rows[0]['subject_id']}):")
            for f in sorted(os.listdir(sample_dir)):
                fpath = os.path.join(sample_dir, f)
                if os.path.isfile(fpath):
                    size = os.path.getsize(fpath) / 1e6
                    print(f"  {f}: {size:.1f} MB")
                else:
                    print(f"  {f}/")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("1. Visually inspect outputs (overlay T1_cropped + mask_cropped)")
    print("2. Check QA/metrics.json for each subject")
    print("3. Proceed to nnU-Net dataset creation")
    print("=" * 70)


if __name__ == '__main__':
    main()
