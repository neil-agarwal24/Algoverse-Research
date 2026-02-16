#!/usr/bin/env python3
"""
Inference entry point for brain vessel segmentation.

This replaces `nnUNetv2_predict` so that NO library files need to be modified.

Usage:
    # Standard inference:
    python predict.py --data /home/ubuntu/COSTA-NEW -i INPUT_DIR -o OUTPUT_DIR

    # With test-time augmentation (mirroring):
    python predict.py --data /home/ubuntu/COSTA-NEW -i INPUT_DIR -o OUTPUT_DIR --tta

    # Specific checkpoint:
    python predict.py --data /home/ubuntu/COSTA-NEW -i INPUT_DIR -o OUTPUT_DIR --checkpoint checkpoint_best.pth

    # Save softmax probabilities:
    python predict.py --data /home/ubuntu/COSTA-NEW -i INPUT_DIR -o OUTPUT_DIR --save_probabilities
"""

import os
import sys
import argparse
import importlib

# ── Step 1: Apply runtime patches ────────────────────────────────────────
_repo_root = os.path.dirname(os.path.abspath(__file__))
_trainers_dir = os.path.join(_repo_root, 'scripts', 'trainers')
sys.path.insert(0, _trainers_dir)

from nnunet_patches import apply_all_patches
apply_all_patches()

# ── Step 2: Register our custom modules ──────────────────────────────────
# Register soft_cldice_loss so any nnunet code can find it
_loss_spec = importlib.util.spec_from_file_location(
    'nnunetv2.training.loss.soft_cldice_loss',
    os.path.join(_trainers_dir, 'soft_cldice_loss.py')
)
_loss_mod = importlib.util.module_from_spec(_loss_spec)
sys.modules['nnunetv2.training.loss.soft_cldice_loss'] = _loss_mod
_loss_spec.loader.exec_module(_loss_mod)

# Register our trainer module so nnUNet's recursive_find_python_class finds it.
# The predict code loads 'trainer_name' from the checkpoint and searches for it
# in the nnunetv2.training.nnUNetTrainer namespace.
_trainer_spec = importlib.util.spec_from_file_location(
    'nnunetv2.training.nnUNetTrainer.nnUNetTrainerCLDicePseudoDice',
    os.path.join(_trainers_dir, 'nnUNetTrainerCLDicePseudoDice.py')
)
_trainer_mod = importlib.util.module_from_spec(_trainer_spec)
sys.modules['nnunetv2.training.nnUNetTrainer.nnUNetTrainerCLDicePseudoDice'] = _trainer_mod
_trainer_spec.loader.exec_module(_trainer_mod)

# Also register the VNet trainer in case checkpoints reference it
_vnet_trainer_path = os.path.join(_trainers_dir, 'nnUNetTrainerVNetCLDice.py')
if os.path.isfile(_vnet_trainer_path):
    _vnet_spec = importlib.util.spec_from_file_location(
        'nnunetv2.training.nnUNetTrainer.nnUNetTrainerVNetCLDice',
        _vnet_trainer_path
    )
    _vnet_mod = importlib.util.module_from_spec(_vnet_spec)
    sys.modules['nnunetv2.training.nnUNetTrainer.nnUNetTrainerVNetCLDice'] = _vnet_mod
    _vnet_spec.loader.exec_module(_vnet_mod)

# ── Step 3: Patch recursive_find_python_class to also check sys.modules ──
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class as _orig_find

def _patched_find_python_class(folder, class_name, current_module):
    """Extended class finder that checks sys.modules before filesystem walk."""
    # First check if the class is in any of our registered modules
    for mod_name, mod in sys.modules.items():
        if mod_name.startswith(current_module) and mod is not None:
            if hasattr(mod, class_name):
                return getattr(mod, class_name)
    # Fall back to original filesystem search
    return _orig_find(folder, class_name, current_module)

# Monkey-patch the find function used by predict
import nnunetv2.utilities.find_class_by_name as _find_module
_find_module.recursive_find_python_class = _patched_find_python_class
# Also patch in the inference module
import nnunetv2.inference.predict_from_raw_data as _predict_module
_predict_module.recursive_find_python_class = _patched_find_python_class
# And in run_training module
import nnunetv2.run.run_training as _run_module
_run_module.recursive_find_python_class = _patched_find_python_class

# ── Step 4: Now safe to import predict ───────────────────────────────────
import torch
from nnunetv2.inference.predict_from_raw_data import predict_from_raw_data


def main():
    parser = argparse.ArgumentParser(
        description='Run brain vessel segmentation inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data root (contains nnUNet_results)')
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Input folder with NIfTI images')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='Output folder for predictions')
    parser.add_argument('--dataset_id', type=str, default='003',
                        help='Dataset ID (default: 003)')
    parser.add_argument('--configuration', type=str, default='3d_fullres',
                        help='Configuration (default: 3d_fullres)')
    parser.add_argument('--plans', type=str, default='nnUNetResEncUNetPlans',
                        help='Plans identifier')
    parser.add_argument('--trainer', type=str, default='nnUNetTrainerCLDicePseudoDice',
                        help='Trainer name (must match what was used during training)')
    parser.add_argument('--folds', nargs='+', type=str, default=None,
                        help='Folds to use (default: auto-detect)')
    parser.add_argument('--checkpoint', type=str, default='checkpoint_final.pth',
                        help='Checkpoint filename (default: checkpoint_final.pth)')
    parser.add_argument('--tta', action='store_true',
                        help='Enable test-time augmentation (mirroring)')
    parser.add_argument('--save_probabilities', action='store_true',
                        help='Save softmax probabilities as .npz')
    parser.add_argument('--step_size', type=float, default=0.5,
                        help='Tile step size for sliding window (default: 0.5)')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device (default: cuda)')

    args = parser.parse_args()

    # Set nnUNet paths
    os.environ['nnUNet_raw'] = os.path.join(args.data, 'nnUNet_raw')
    os.environ['nnUNet_preprocessed'] = os.path.join(args.data, 'nnUNet_preprocessed')
    os.environ['nnUNet_results'] = os.path.join(args.data, 'nnUNet_results')

    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
    dataset_name = maybe_convert_to_dataset_name(args.dataset_id)

    # Build model output dir path
    model_dir = os.path.join(
        args.data, 'nnUNet_results', dataset_name,
        f'{args.trainer}__{args.plans}__{args.configuration}'
    )

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    device = torch.device(args.device)
    use_folds = tuple(int(f) for f in args.folds) if args.folds else None

    predict_from_raw_data(
        list_of_lists_or_source_folder=args.input,
        output_folder=args.output,
        model_training_output_dir=model_dir,
        use_folds=use_folds,
        tile_step_size=args.step_size,
        use_gaussian=True,
        use_mirroring=args.tta,
        perform_everything_on_gpu=True if args.device == 'cuda' else False,
        verbose=True,
        save_probabilities=args.save_probabilities,
        overwrite=True,
        checkpoint_name=args.checkpoint,
        device=device
    )


if __name__ == '__main__':
    main()
