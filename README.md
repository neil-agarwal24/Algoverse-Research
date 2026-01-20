# Brain Vessel Segmentation with Confidence Intervals

Deep learning pipeline for brain vessel segmentation from anatomical MRI (T1w + T2w) with topology-preserving clDice loss and confidence calibration.

## Overview

This repository implements an enhanced brain vessel segmentation pipeline building on the [anat2vessels](https://www.biorxiv.org/content/10.1101/2025.05.06.652518v1) methodology with the following research contributions:

- **Topology-preserving clDice loss**: Enhanced loss function for maintaining vessel connectivity
- **Training pseudo-dice monitoring**: Overfitting detection for pseudo-label training
- **Boundary-aware sampling**: Improved learning at vessel edges
- **Lesion-aware sampling**: 50% foreground oversampling for rare structures

### Planned Enhancements (In Development)
- Encoder pretraining via image reconstruction (autoencoder)
- Adversarial training for robustness (FGSM/PGD)
- Confidence calibration (temperature scaling, spatial calibration)
- Uncertainty quantification (ECE, Brier score)

## Architecture

- **Model**: nnU-Net ResEncUNet-L (3D)
- **Input**: Dual-channel (T1w + T2w MRI)
- **Output**: Binary vessel segmentation with calibrated probabilities
- **Loss**: Cross-Entropy + Dice + Soft clDice (weights: 1.0, 1.0, 0.8)

## Repository Structure

```
.
├── scripts/
│   ├── trainers/
│   │   ├── nnUNetTrainerCLDicePseudoDice.py  # Main trainer with clDice
│   │   ├── nnUNetTrainerPseudoDice.py        # Baseline with monitoring
│   │   └── soft_cldice_loss.py                # clDice implementation
│   ├── registration.py                        # MRI registration pipeline
│   ├── create_nnunet_dataset.py              # Dataset creation
│   ├── match_subjects.py                     # Subject matching (T1/T2/MRA)
│   ├── sanity_check_training.py              # Pre-training validation
│   └── ...                                    # Additional preprocessing
├── _anat2vessels_README.md                    # Original anat2vessels docs
└── setup_env.sh                               # Environment setup
```

## Installation

```bash
# Clone repository
git clone https://github.com/neil-agarwal24/Algoverse-Research.git
cd Algoverse-Research

# Set up environment
bash setup_env.sh

# Install nnU-Net (required)
pip install nnunetv2
```

## Data Requirements

This pipeline requires:
- **T1-weighted MRI** (anatomical)
- **T2-weighted MRI** (anatomical)
- **MRA scans** (for generating ground truth vessel masks via COSTA)

Data is NOT included in this repository. Download instructions:
- IXI Dataset: https://brain-development.org/ixi-dataset/
- COSTA vessel masks: Use COSTA segmentation tool on MRA

## Usage

### 1. Preprocessing

```bash
# Match T1/T2/MRA subjects
python scripts/match_subjects.py

# Register images to MRA space
python scripts/registration.py

# Create nnU-Net dataset
python scripts/create_nnunet_dataset.py
```

### 2. Training

```bash
# Train with clDice loss (recommended)
nnUNetv2_train DATASET_ID 3d_fullres FOLD \
  -tr nnUNetTrainerCLDicePseudoDice \
  -p nnUNetResEncUNetLPlans

# Train baseline (standard Dice only)
nnUNetv2_train DATASET_ID 3d_fullres FOLD \
  -tr nnUNetTrainerPseudoDice \
  -p nnUNetResEncUNetLPlans
```

### 3. Inference

```bash
nnUNetv2_predict -d DATASET_ID -i INPUT_FOLDER -o OUTPUT_FOLDER \
  -tr nnUNetTrainerCLDicePseudoDice -c 3d_fullres \
  -p nnUNetResEncUNetLPlans -f 0 1 2 3 4
```

## Key Features

### clDice Loss (Topology Preservation)
The soft clDice loss computes vessel skeletons using morphological operations and optimizes for centerline overlap, ensuring vessel continuity and connectivity.

### Overfitting Detection
Training pseudo-dice is computed on each training batch and compared to validation dice. Large gaps (>0.1) indicate overfitting to noisy pseudo-labels.

### Boundary-Aware Sampling
Forces the model to sample patches near vessel boundaries where segmentation is most challenging.

## Research Context

This work supports research on:
1. **Confidence calibration** for medical image segmentation
2. **Adversarial robustness** across scanner/protocol variations
3. **Encoder pretraining** for limited labeled data scenarios
4. **Uncertainty quantification** for clinical decision support

## Expected Performance

- **Dice Coefficient**: ~0.55-0.62 on IXI test set (depends on vessel definition)
- **Training time**: ~24-48 hours per fold (NVIDIA A100/V100)
- **Memory**: ~16-24 GB GPU RAM

## Citation

If you use this code, please cite:

```bibtex
@article{gilmore2025vessels,
  title={Vessels hiding in plain sight: quantifying brain vascular morphology in anatomical MR images using deep learning},
  author={Gilmore, Asa and Eshun, Anita Esi and Wu, Yue and Lee, Aaron Y and Rokem, Ariel},
  journal={bioRxiv},
  year={2025}
}
```

## License

This project builds upon the anat2vessels pipeline. Please refer to the original license terms.

## Contact

For questions or collaboration: [neil-agarwal24@users.noreply.github.com]

## Acknowledgments

- Original anat2vessels implementation: Gilmore et al., 2025
- nnU-Net framework: Isensee et al., 2021
- clDice loss: Shit et al., 2021 (CVPR)
