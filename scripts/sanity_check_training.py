#!/usr/bin/env python
"""
Sanity Check Script for nnU-Net Training
=========================================
Runs a quick validation to ensure training pipeline works correctly.

Validates:
1. Environment variables are set
2. Dataset files exist and are readable
3. Model can be initialized
4. Forward/backward pass works
5. Loss decreases over a few iterations
6. No NaN/Inf values appear

Usage:
    python sanity_check_training.py
    python sanity_check_training.py --dataset 001 --fold 0 --batches 20
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_environment():
    """Check that all required environment variables are set."""
    print("\n" + "="*60)
    print("1. ENVIRONMENT CHECK")
    print("="*60)
    
    required_vars = ['nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results']
    issues = []
    
    for var in required_vars:
        value = os.environ.get(var)
        if value is None:
            issues.append(f"  ❌ {var} is NOT SET")
        elif not Path(value).exists():
            issues.append(f"  WARNING: {var}={value} (path does not exist)")
        else:
            print(f"  ✅ {var}={value}")
    
    if issues:
        for issue in issues:
            print(issue)
        return False
    
    return True


def check_cuda():
    """Check CUDA availability and GPU info."""
    print("\n" + "="*60)
    print("2. CUDA/GPU CHECK")
    print("="*60)
    
    try:
        import torch
        
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {props.name}")
                print(f"    - Memory: {props.total_memory / 1e9:.1f} GB")
                print(f"    - Compute capability: {props.major}.{props.minor}")
            return True
        else:
            print("  WARNING: CUDA not available - will use CPU (slow!)")
            return True  # Can still run on CPU
            
    except ImportError:
        print("  ❌ PyTorch not installed!")
        return False


def check_dataset(dataset_id=1):
    """Check that dataset files exist and are readable."""
    print("\n" + "="*60)
    print("3. DATASET CHECK")
    print("="*60)
    
    nnUNet_raw = os.environ.get('nnUNet_raw', '/home/ubuntu/COSTA/nnUNet_raw')
    nnUNet_preprocessed = os.environ.get('nnUNet_preprocessed', '/home/ubuntu/COSTA/nnUNet_preprocessed')
    
    dataset_name = f"Dataset{dataset_id:03d}_BrainVessels"
    
    raw_path = Path(nnUNet_raw) / dataset_name
    prep_path = Path(nnUNet_preprocessed) / dataset_name
    
    checks = [
        (raw_path / "dataset.json", "Dataset JSON (raw)"),
        (raw_path / "imagesTr", "Training images"),
        (raw_path / "labelsTr", "Training labels"),
        (prep_path / "dataset.json", "Dataset JSON (preprocessed)"),
        (prep_path / "nnUNetPlans.json", "nnU-Net Plans"),
        (prep_path / "splits_final.json", "CV Splits"),
        (prep_path / "nnUNetPlans_3d_fullres", "Preprocessed 3D data"),
    ]
    
    all_ok = True
    for path, description in checks:
        if path.exists():
            print(f"  ✅ {description}: {path}")
        else:
            print(f"  ❌ {description}: {path} (MISSING)")
            all_ok = False
    
    # Check file counts
    if (raw_path / "imagesTr").exists():
        n_images = len(list((raw_path / "imagesTr").glob("*.nii.gz")))
        print(f"  [INFO] Training images: {n_images} files")
        
    if (raw_path / "labelsTr").exists():
        n_labels = len(list((raw_path / "labelsTr").glob("*.nii.gz")))
        print(f"  [INFO] Training labels: {n_labels} files")
    
    # Load and show dataset info
    dataset_json_path = prep_path / "dataset.json"
    if dataset_json_path.exists():
        with open(dataset_json_path) as f:
            ds_info = json.load(f)
        print(f"\n  Dataset Info:")
        print(f"    - Name: {ds_info.get('name', 'N/A')}")
        print(f"    - Channels: {ds_info.get('channel_names', {})}")
        print(f"    - Labels: {ds_info.get('labels', {})}")
        print(f"    - Num Training: {ds_info.get('numTraining', 'N/A')}")
        print(f"    - Num Test: {ds_info.get('numTest', 'N/A')}")
    
    return all_ok


def check_nnunet_imports():
    """Check that nnU-Net can be imported."""
    print("\n" + "="*60)
    print("4. nnU-Net IMPORT CHECK")
    print("="*60)
    
    imports = [
        ("nnunetv2", "nnU-Net v2 base"),
        ("nnunetv2.training.nnUNetTrainer.nnUNetTrainer", "nnUNetTrainer"),
        ("nnunetv2.paths", "nnU-Net paths"),
        ("nnunetv2.utilities.plans_handling.plans_handler", "Plans handler"),
    ]
    
    all_ok = True
    for module, description in imports:
        try:
            __import__(module)
            print(f"  ✅ {description}: {module}")
        except ImportError as e:
            print(f"  ❌ {description}: {module} ({e})")
            all_ok = False
    
    return all_ok


def run_mini_training(dataset_id=1, fold=0, num_batches=10):
    """Run a few training iterations to verify everything works."""
    print("\n" + "="*60)
    print("5. MINI TRAINING TEST")
    print("="*60)
    
    import torch
    import numpy as np
    
    try:
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        from nnunetv2.paths import nnUNet_preprocessed, nnUNet_results
        
        dataset_name = f"Dataset{dataset_id:03d}_BrainVessels"
        
        print(f"  Initializing trainer for {dataset_name}, fold {fold}...")
        
        # Initialize trainer
        trainer = nnUNetTrainer(
            plans=dataset_name,
            configuration='3d_fullres', 
            fold=fold,
            dataset_json=str(Path(nnUNet_preprocessed) / dataset_name / "dataset.json"),
        )
        
        # Set to sanity check mode
        trainer.num_epochs = 1
        print(f"  ✅ Trainer initialized")
        
        # Initialize network and data
        print(f"  Initializing network and data loaders...")
        trainer.initialize()
        print(f"  ✅ Network and data loaders ready")
        
        # Get network info
        n_params = sum(p.numel() for p in trainer.network.parameters())
        print(f"  [INFO] Network parameters: {n_params:,}")
        
        # Run a few batches
        print(f"\n  Running {num_batches} training iterations...")
        losses = []
        
        trainer.network.train()
        dataloader_iter = iter(trainer.dataloader_train)
        
        for batch_idx in range(num_batches):
            try:
                batch = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(trainer.dataloader_train)
                batch = next(dataloader_iter)
            
            # Get data
            data = batch['data'].to(trainer.device)
            target = batch['target']
            if isinstance(target, list):
                target = [t.to(trainer.device) for t in target]
            else:
                target = target.to(trainer.device)
            
            # Forward pass
            trainer.optimizer.zero_grad()
            output = trainer.network(data)
            loss = trainer.loss(output, target)
            
            # Check for NaN
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  ❌ NaN/Inf detected at batch {batch_idx}!")
                return False
            
            # Backward pass
            loss.backward()
            trainer.optimizer.step()
            
            losses.append(loss.item())
            
            if batch_idx % 3 == 0:
                print(f"    Batch {batch_idx+1}/{num_batches}: Loss = {loss.item():.4f}")
        
        # Analyze results
        print(f"\n  Results:")
        print(f"    - First batch loss: {losses[0]:.4f}")
        print(f"    - Last batch loss: {losses[-1]:.4f}")
        print(f"    - Mean loss: {np.mean(losses):.4f}")
        print(f"    - Std loss: {np.std(losses):.4f}")
        
        # Check if loss is reasonable
        if losses[-1] < losses[0]:
            print(f"    ✅ Loss decreased from {losses[0]:.4f} to {losses[-1]:.4f}")
        else:
            print(f"    WARNING: Loss did not clearly decrease (may need more iterations)")
        
        # GPU memory check
        if torch.cuda.is_available():
            mem_allocated = torch.cuda.max_memory_allocated() / 1e9
            mem_reserved = torch.cuda.max_memory_reserved() / 1e9
            print(f"\n    GPU Memory:")
            print(f"      - Allocated: {mem_allocated:.2f} GB")
            print(f"      - Reserved: {mem_reserved:.2f} GB")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error during mini training: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Sanity check for nnU-Net training")
    parser.add_argument('--dataset', type=int, default=1, help='Dataset ID (default: 1)')
    parser.add_argument('--fold', type=int, default=0, help='Fold number (default: 0)')
    parser.add_argument('--batches', type=int, default=10, help='Number of batches to run (default: 10)')
    parser.add_argument('--skip-training', action='store_true', help='Skip the mini training test')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("nnU-Net SANITY CHECK")
    print(f"Dataset: {args.dataset}, Fold: {args.fold}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    results = {}
    
    # Run checks
    results['environment'] = check_environment()
    results['cuda'] = check_cuda()
    results['dataset'] = check_dataset(args.dataset)
    results['imports'] = check_nnunet_imports()
    
    if not args.skip_training and all(results.values()):
        results['training'] = run_mini_training(args.dataset, args.fold, args.batches)
    elif args.skip_training:
        print("\n⏭️ Skipping mini training test (--skip-training)")
        results['training'] = None
    else:
        print("\n⏭️ Skipping mini training test (previous checks failed)")
        results['training'] = None
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    all_passed = True
    for check, passed in results.items():
        if passed is None:
            status = "⏭️ SKIPPED"
        elif passed:
            status = "✅ PASSED"
        else:
            status = "❌ FAILED"
            all_passed = False
        print(f"  {check.upper():15} {status}")
    
    print("\n" + "="*60)
    if all_passed:
        print("[SUCCESS] ALL CHECKS PASSED - Ready for training!")
    else:
        print("[FAILED] SOME CHECKS FAILED - Please fix issues above")
    print("="*60 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
