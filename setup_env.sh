#!/bin/bash
python3 -m venv ~/costa_env
source ~/costa_env/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install antspyx nnunetv2 pandas tqdm nibabel
export nnUNet_raw="/home/ubuntu/COSTA-NEW/nnUNet_raw"
export nnUNet_preprocessed="/home/ubuntu/COSTA-NEW/nnUNet_preprocessed"
export nnUNet_results="/home/ubuntu/COSTA-NEW/nnUNet_results"
echo "Done! Run: source ~/costa_env/bin/activate"
