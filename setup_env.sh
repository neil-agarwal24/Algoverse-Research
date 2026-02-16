#!/bin/bash
# ============================================================
# Setup environment for brain vessel segmentation
# This installs packages WITHOUT modifying any library code.
# ============================================================
set -euo pipefail

echo "Setting up environment..."

# Install core packages
pip install --upgrade pip
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install nnunetv2==2.1 dynamic-network-architectures==0.4.2
pip install numpy==1.26.4 nibabel==5.3.3 pandas tqdm scipy scikit-image
pip install connected-components-3d blosc2 seaborn matplotlib

echo ""
echo "Setup complete! No library files were modified."
echo ""
echo "Usage:"
echo "  # Set data path & train:"
echo "  python train.py --data /path/to/COSTA-NEW"
echo ""
echo "  # Run inference:"
echo "  python predict.py --data /path/to/COSTA-NEW -i INPUT -o OUTPUT"
