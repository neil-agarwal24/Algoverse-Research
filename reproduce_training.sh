#!/bin/bash
set -euo pipefail

# ============================================================
# reproduce_training.sh
# One-script reproduction of brain vessel segmentation training v4
# Run from the Algoverse-Research repo root
# ============================================================

echo "=========================================="
echo "Brain Vessel Segmentation - Training v4"
echo "Reproduction Setup Script"
echo "=========================================="

# ---------- Configuration ----------
# Set these to your desired data paths (absolute paths)
DATA_ROOT="${DATA_ROOT:-$(pwd)}"
export nnUNet_raw="${nnUNet_raw:-$DATA_ROOT/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$DATA_ROOT/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$DATA_ROOT/nnUNet_results}"

echo ""
echo "Using paths:"
echo "  nnUNet_raw:          $nnUNet_raw"
echo "  nnUNet_preprocessed: $nnUNet_preprocessed"
echo "  nnUNet_results:      $nnUNet_results"
echo ""

# ---------- Step 1: Install packages ----------
echo "[1/5] Installing Python packages..."
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install nnunetv2==2.1 dynamic-network-architectures==0.4.2
pip install numpy==1.26.4 nibabel==5.3.3 pandas tqdm scipy scikit-image connected-components-3d blosc2

# ---------- Step 2: Find nnunetv2 install location ----------
echo ""
echo "[2/5] Locating nnunetv2 installation..."
SITE=$(python3 -c "import nnunetv2; print(nnunetv2.__path__[0])")
echo "  Found at: $SITE"

# ---------- Step 3: Copy custom trainer + loss ----------
echo ""
echo "[3/5] Installing custom trainer and loss files..."

cp scripts/trainers/nnUNetTrainerCLDicePseudoDice.py "$SITE/training/nnUNetTrainer/"
echo "  ✓ nnUNetTrainerCLDicePseudoDice.py → $SITE/training/nnUNetTrainer/"

cp scripts/trainers/soft_cldice_loss.py "$SITE/training/loss/"
echo "  ✓ soft_cldice_loss.py → $SITE/training/loss/"

# Optional V-Net trainer (not used in v4, but available)
if [[ -f scripts/trainers/nnUNetTrainerVNetCLDice.py ]]; then
    cp scripts/trainers/nnUNetTrainerVNetCLDice.py "$SITE/training/nnUNetTrainer/"
    cp scripts/trainers/vnet_nnunet.py "$SITE/training/nnUNetTrainer/"
    echo "  ✓ V-Net trainer files copied (optional)"
fi

# ---------- Step 4: Copy plans JSON ----------
echo ""
echo "[4/5] Setting up plans JSON..."

PLANS_DIR="$nnUNet_preprocessed/Dataset003_BrainVessels568"
mkdir -p "$PLANS_DIR"

if [[ -f nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetResEncUNetPlans.json ]]; then
    cp nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetResEncUNetPlans.json "$PLANS_DIR/"
    echo "  ✓ nnUNetResEncUNetPlans.json copied"
else
    echo "  ⚠ nnUNetResEncUNetPlans.json not found in repo. Copy it manually."
fi

# Copy other metadata if present
for f in dataset.json dataset_fingerprint.json splits_final.json; do
    if [[ -f "nnUNet_preprocessed/Dataset003_BrainVessels568/$f" ]]; then
        cp "nnUNet_preprocessed/Dataset003_BrainVessels568/$f" "$PLANS_DIR/"
        echo "  ✓ $f copied"
    fi
done

# ---------- Step 5: Verify ----------
echo ""
echo "[5/5] Verification..."

# Check trainer can be imported
python3 -c "
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerCLDicePseudoDice import nnUNetTrainerCLDicePseudoDice
print('  ✓ nnUNetTrainerCLDicePseudoDice imports successfully')
from nnunetv2.training.loss.soft_cldice_loss import DC_and_clDice_loss
print('  ✓ DC_and_clDice_loss imports successfully')
"

# Check preprocessed data exists
if [[ -d "$PLANS_DIR/nnUNetPlans_3d_fullres" ]]; then
    N_FILES=$(ls "$PLANS_DIR/nnUNetPlans_3d_fullres/"*.b2nd 2>/dev/null | wc -l)
    echo "  ✓ Preprocessed data found: $N_FILES .b2nd files"
else
    echo "  ⚠ Preprocessed data NOT found at $PLANS_DIR/nnUNetPlans_3d_fullres/"
    echo "    You need to transfer ~55GB of preprocessed data from the source machine."
    echo "    rsync -avzP source:/path/nnUNet_preprocessed/Dataset003_BrainVessels568/ $PLANS_DIR/"
fi

# Check GPU
python3 -c "
import torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f'  ✓ GPU: {name} ({mem:.0f} GB)')
    if mem < 40:
        print('  ⚠ Warning: <40GB VRAM. May need smaller batch_size in plans JSON.')
else:
    print('  ✗ No GPU detected! Training requires CUDA.')
" 2>/dev/null || echo "  ⚠ Could not check GPU"

echo ""
echo "=========================================="
echo "Setup complete!"
echo ""
echo "Add these to your ~/.bashrc:"
echo "  export nnUNet_raw=\"$nnUNet_raw\""
echo "  export nnUNet_preprocessed=\"$nnUNet_preprocessed\""
echo "  export nnUNet_results=\"$nnUNet_results\""
echo ""
echo "To start training:"
echo "  nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainerCLDicePseudoDice -p nnUNetResEncUNetPlans"
echo ""
echo "To resume from a checkpoint (if transferring results dir):"
echo "  nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainerCLDicePseudoDice -p nnUNetResEncUNetPlans --c"
echo "=========================================="
