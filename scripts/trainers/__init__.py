"""
Custom nnUNet trainers for COSTA brain vessel segmentation project.

Available trainers:
- nnUNetTrainerPseudoDice: Logs both training and validation pseudo dice
- nnUNetTrainerCLDicePseudoDice: Vessel specialist (clDice + Boundary-aware + 50% oversampling)
- nnUNetTrainerVNetCLDice: V-Net architecture with same loss/sampling as CLDicePseudoDice

Usage:
    nnUNetv2_train DATASET CONFIG FOLD -tr nnUNetTrainerCLDicePseudoDice
    nnUNetv2_train DATASET CONFIG FOLD -tr nnUNetTrainerVNetCLDice -p nnUNetResEncUNetPlans
"""

from .nnUNetTrainerPseudoDice import nnUNetTrainerPseudoDice
from .nnUNetTrainerCLDicePseudoDice import nnUNetTrainerCLDicePseudoDice
from .nnUNetTrainerVNetCLDice import nnUNetTrainerVNetCLDice