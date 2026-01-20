"""
Custom nnUNet trainers for COSTA brain vessel segmentation project.

Available trainers:
- nnUNetTrainerPseudoDice: Logs both training and validation pseudo dice
- nnUNetTrainerCLDicePseudoDice: Vessel specialist (clDice + Boundary-aware + 50% oversampling)

Usage:
    nnUNetv2_train DATASET CONFIG FOLD -tr nnUNetTrainerCLDicePseudoDice
"""

from .nnUNetTrainerPseudoDice import nnUNetTrainerPseudoDice
from .nnUNetTrainerCLDicePseudoDice import nnUNetTrainerCLDicePseudoDice