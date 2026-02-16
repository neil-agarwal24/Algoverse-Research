#!/usr/bin/env python3
"""
Training entry point for brain vessel segmentation.

This replaces `nnUNetv2_train` so that NO library files need to be modified.
All custom code lives in this repository.

Usage:
    # Standard training (from Algoverse-Research repo root):
    python train.py --data /home/ubuntu/COSTA-NEW

    # Continue from checkpoint:
    python train.py --data /home/ubuntu/COSTA-NEW --continue_training

    # Custom fold/config:
    python train.py --data /home/ubuntu/COSTA-NEW --fold 0 --dataset_id 003

    # Validation only:
    python train.py --data /home/ubuntu/COSTA-NEW --val
"""

import os
import sys
import argparse

# ── Step 1: Apply runtime patches BEFORE any nnunet imports ──────────────
# This patches nnunet's PolyLR (PyTorch 2.7 compat) and dataset loading (blosc2)
# at runtime, so we never modify installed library files.
_repo_root = os.path.dirname(os.path.abspath(__file__))
_trainers_dir = os.path.join(_repo_root, 'scripts', 'trainers')
sys.path.insert(0, _trainers_dir)

from nnunet_patches import apply_all_patches
apply_all_patches()

# ── Step 2: Register our custom loss module in sys.modules ───────────────
# The trainer imports `from soft_cldice_loss import ...` via sys.path.
# But if any other code tries `from nnunetv2.training.loss.soft_cldice_loss import ...`,
# this ensures it finds our version.
import importlib.util
_loss_spec = importlib.util.spec_from_file_location(
    'nnunetv2.training.loss.soft_cldice_loss',
    os.path.join(_trainers_dir, 'soft_cldice_loss.py')
)
_loss_mod = importlib.util.module_from_spec(_loss_spec)
sys.modules['nnunetv2.training.loss.soft_cldice_loss'] = _loss_mod
_loss_spec.loader.exec_module(_loss_mod)

# ── Step 3: Now safe to import nnunet ────────────────────────────────────
import torch
import torch.cuda
from torch.backends import cudnn
from batchgenerators.utilities.file_and_folder_operations import join, isfile, load_json
from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.run.load_pretrained_weights import load_pretrained_weights
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

# Import our trainer directly (no filesystem search needed)
from nnUNetTrainerCLDicePseudoDice import nnUNetTrainerCLDicePseudoDice


def run_training(args):
    """Run training using our custom trainer, bypassing nnUNet's CLI lookup."""

    # Set nnUNet paths
    os.environ['nnUNet_raw'] = os.path.join(args.data, 'nnUNet_raw')
    os.environ['nnUNet_preprocessed'] = os.path.join(args.data, 'nnUNet_preprocessed')
    os.environ['nnUNet_results'] = os.path.join(args.data, 'nnUNet_results')

    # Re-import paths after setting env vars (nnunet reads them at import time)
    import nnunetv2.paths
    importlib.reload(nnunetv2.paths)
    from nnunetv2.paths import nnUNet_preprocessed as preprocessed_path

    dataset_name = maybe_convert_to_dataset_name(args.dataset_id)
    preprocessed_folder = join(preprocessed_path, dataset_name)

    # Sync config files from repo to data dir if missing
    repo_configs = join(_repo_root, 'configs')
    config_files = [args.plans + '.json', 'dataset.json', 'dataset_fingerprint.json', 'splits_final.json']
    for cfg_name in config_files:
        target = join(preprocessed_folder, cfg_name)
        source = join(repo_configs, cfg_name)
        if not isfile(target) and isfile(source):
            import shutil
            os.makedirs(preprocessed_folder, exist_ok=True)
            shutil.copy2(source, target)
            print(f"Synced config from repo: {cfg_name}")

    plans_file = join(preprocessed_folder, args.plans + '.json')
    if not isfile(plans_file):
        raise FileNotFoundError(f"Plans file not found: {plans_file}\n"
                                f"Also checked repo configs: {join(repo_configs, args.plans + '.json')}")

    plans = load_json(plans_file)
    dataset_json = load_json(join(preprocessed_folder, 'dataset.json'))

    # Configure device
    if args.device == 'cuda':
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        device = torch.device('cuda')
    elif args.device == 'cpu':
        import multiprocessing
        torch.set_num_threads(multiprocessing.cpu_count())
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    # Instantiate trainer directly — no filesystem class search needed
    fold = int(args.fold) if args.fold != 'all' else args.fold
    trainer = nnUNetTrainerCLDicePseudoDice(
        plans=plans,
        configuration=args.configuration,
        fold=fold,
        dataset_json=dataset_json,
        unpack_dataset=not args.use_compressed,
        device=device
    )

    if args.disable_checkpointing:
        trainer.disable_checkpointing = True

    # Handle checkpoint loading
    if args.continue_training and args.pretrained_weights:
        raise RuntimeError('Cannot both continue training AND load pretrained weights.')

    if args.continue_training:
        ckpt = join(trainer.output_folder, 'checkpoint_final.pth')
        if not isfile(ckpt):
            ckpt = join(trainer.output_folder, 'checkpoint_latest.pth')
        if not isfile(ckpt):
            ckpt = join(trainer.output_folder, 'checkpoint_best.pth')
        if isfile(ckpt):
            trainer.load_checkpoint(ckpt)
        else:
            print("WARNING: No checkpoint found to continue from. Starting fresh.")
    elif args.val:
        ckpt = join(trainer.output_folder, 'checkpoint_final.pth')
        if not isfile(ckpt):
            raise RuntimeError("Cannot run validation — no checkpoint_final.pth found.")
        trainer.load_checkpoint(ckpt)
    elif args.pretrained_weights:
        if not trainer.was_initialized:
            trainer.initialize()
        load_pretrained_weights(trainer.network, args.pretrained_weights, verbose=True)

    # Run
    if torch.cuda.is_available():
        cudnn.deterministic = False
        cudnn.benchmark = True

    if not args.val:
        trainer.run_training()

    trainer.perform_actual_validation(args.npz)


def main():
    parser = argparse.ArgumentParser(
        description='Train brain vessel segmentation (nnUNet + clDice)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --data /home/ubuntu/COSTA-NEW
  python train.py --data /home/ubuntu/COSTA-NEW --continue_training
  python train.py --data /home/ubuntu/COSTA-NEW --val
        """
    )
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data root (contains nnUNet_raw, nnUNet_preprocessed, nnUNet_results)')
    parser.add_argument('--dataset_id', type=str, default='003',
                        help='Dataset ID (default: 003)')
    parser.add_argument('--configuration', type=str, default='3d_fullres',
                        help='nnUNet configuration (default: 3d_fullres)')
    parser.add_argument('--fold', type=str, default='0',
                        help='Fold number or "all" (default: 0)')
    parser.add_argument('--plans', type=str, default='nnUNetResEncUNetPlans',
                        help='Plans identifier (default: nnUNetResEncUNetPlans)')
    parser.add_argument('--pretrained_weights', type=str, default=None,
                        help='Path to pretrained weights .pth file')
    parser.add_argument('--continue_training', action='store_true',
                        help='Continue from latest checkpoint')
    parser.add_argument('--val', action='store_true',
                        help='Run validation only (requires trained model)')
    parser.add_argument('--npz', action='store_true',
                        help='Save softmax predictions as .npz')
    parser.add_argument('--use_compressed', action='store_true',
                        help='Use compressed data (no unpacking)')
    parser.add_argument('--disable_checkpointing', action='store_true',
                        help='Disable checkpoint saving')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu', 'mps'],
                        help='Device (default: cuda)')

    args = parser.parse_args()
    run_training(args)


if __name__ == '__main__':
    main()
