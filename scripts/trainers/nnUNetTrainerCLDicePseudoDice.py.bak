"""
nnUNet Trainer with clDice Loss and Training Pseudo Dice Logging

This trainer combines:
1. clDice loss for topology-preserving vessel segmentation
2. Training pseudo dice logging for overfitting detection

clDice (centerline Dice) is specifically designed for tubular structures:
- Weights loss based on skeleton/centerline voxels
- Preserves thin vessel connectivity
- Critical for small vessel detection

Usage:
    nnUNetv2_train DATASET CONFIG FOLD -tr nnUNetTrainerCLDicePseudoDice

Loss composition:
- Cross-Entropy (weight: 1.0) - handles class imbalance
- Soft Dice (weight: 1.0) - volumetric overlap  
- Soft clDice (weight: 0.5) - topology preservation

Reference:
- Shit et al. "clDice - A Novel Topology-Preserving Loss Function" CVPR 2021
"""

import numpy as np
import torch
from torch import nn
from typing import List, Dict
from time import time

from batchgenerators.utilities.file_and_folder_operations import join
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import seaborn as sns

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.logging.nnunet_logger import nnUNetLogger
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.helpers import dummy_context, softmax_helper_dim1
from torch import autocast
from torch import distributed as dist

# Augmentation imports for overriding get_training_transforms
from typing import Union, Tuple
from batchgenerators.transforms.abstract_transforms import AbstractTransform
from batchgenerators.transforms.color_transforms import (
    BrightnessMultiplicativeTransform, ContrastAugmentationTransform, GammaTransform
)
from batchgenerators.transforms.noise_transforms import GaussianNoiseTransform, GaussianBlurTransform
from batchgenerators.transforms.resample_transforms import SimulateLowResolutionTransform
from batchgenerators.transforms.spatial_transforms import SpatialTransform, MirrorTransform
from batchgenerators.transforms.utility_transforms import (
    RemoveLabelTransform, RenameTransform, NumpyToTensor
)
from batchgenerators.transforms.abstract_transforms import Compose
from nnunetv2.training.data_augmentation.custom_transforms.transforms_for_dummy_2d import (
    Convert2DTo3DTransform, Convert3DTo2DTransform
)
from nnunetv2.training.data_augmentation.custom_transforms.masking import MaskTransform
from nnunetv2.training.data_augmentation.custom_transforms.deep_supervision_donwsampling import \
    DownsampleSegForDSTransform2
from nnunetv2.training.data_augmentation.custom_transforms.cascade_transforms import (
    MoveSegAsOneHotToData, ApplyRandomBinaryOperatorTransform,
    RemoveRandomConnectedComponentFromOneHotEncodingTransform
)
from nnunetv2.training.data_augmentation.custom_transforms.region_based_training import \
    ConvertSegmentationToRegionsTransform

# Import clDice loss — always use local copy (no library modifications)
import os as _os
import sys as _sys
_trainers_dir = _os.path.dirname(_os.path.abspath(__file__))
if _trainers_dir not in _sys.path:
    _sys.path.insert(0, _trainers_dir)
from soft_cldice_loss import SoftclDiceLoss, DC_and_clDice_loss

class nnUNetLoggerCLDice(nnUNetLogger):
    """
    Extended logger that supports training pseudo dice and clDice-specific metrics.
    """
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        # Add custom keys for training metrics
        self.my_fantastic_logging['train_pseudo_dice'] = list()
        self.my_fantastic_logging['train_dice_per_class'] = list()
    
    def plot_progress_png(self, output_folder):
        """Extended plotting with train vs val pseudo dice comparison."""
        epoch = min([len(i) for i in self.my_fantastic_logging.values()]) - 1
        if epoch < 0:
            return
            
        sns.set(font_scale=2.5)
        fig, ax_all = plt.subplots(4, 1, figsize=(30, 72))
        
        x_values = list(range(epoch + 1))
        
        # Plot 1: Losses
        ax = ax_all[0]
        ax.plot(x_values, self.my_fantastic_logging['train_losses'][:epoch + 1], 
                color='b', ls='-', label="loss_tr (CE+Dice)", linewidth=4)
        ax.plot(x_values, self.my_fantastic_logging['val_losses'][:epoch + 1], 
                color='r', ls='-', label="loss_val", linewidth=4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(loc=(0, 1))
        ax.set_title("Training and Validation Loss (CE + Dice)")
        
        # Plot 2: Pseudo Dice (train vs val)
        ax = ax_all[1]
        ax.plot(x_values, self.my_fantastic_logging['train_pseudo_dice'][:epoch + 1], 
                color='b', ls='-', label="train_pseudo_dice", linewidth=4)
        ax.plot(x_values, self.my_fantastic_logging['mean_fg_dice'][:epoch + 1], 
                color='r', ls='-', label="val_pseudo_dice", linewidth=4)
        ax.plot(x_values, self.my_fantastic_logging['ema_fg_dice'][:epoch + 1], 
                color='g', ls='--', label="val_ema_dice", linewidth=3)
        ax.set_xlabel("epoch")
        ax.set_ylabel("pseudo dice")
        ax.set_ylim([0, 1])
        ax.legend(loc=(0, 1))
        ax.set_title("Train vs Val Pseudo Dice (gap = overfitting indicator)")
        
        # Plot 3: Epoch duration
        ax = ax_all[2]
        ax.plot(x_values, [i - j for i, j in zip(
            self.my_fantastic_logging['epoch_end_timestamps'][:epoch + 1],
            self.my_fantastic_logging['epoch_start_timestamps'][:epoch + 1])], 
            color='b', ls='-', label="epoch duration", linewidth=4)
        ylim = [0] + [ax.get_ylim()[1]]
        ax.set(ylim=ylim)
        ax.set_xlabel("epoch")
        ax.set_ylabel("time [s]")
        ax.legend(loc=(0, 1))
        ax.set_title("Epoch Duration")
        
        # Plot 4: Learning rate
        ax = ax_all[3]
        ax.plot(x_values, self.my_fantastic_logging['lrs'][:epoch + 1], 
                color='b', ls='-', label="learning rate", linewidth=4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("learning rate")
        ax.legend(loc=(0, 1))
        ax.set_title("Learning Rate Schedule (PolyLR)")
        
        plt.tight_layout()
        fig.savefig(join(output_folder, "progress.png"))
        plt.close()


class nnUNetTrainerCLDicePseudoDice(nnUNetTrainer):
    """
    nnUNet trainer with clDice loss and training pseudo dice logging.
    
    Features:
    - clDice loss for topology-preserving vessel segmentation
    - Training pseudo dice logging for overfitting detection
    - Generalization gap warnings
    
    Loss weights (can be adjusted):
    - CE: 1.0
    - Dice: 1.0
    - clDice: 0.5
    """
    
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):
        super().__init__(plans=plans, configuration=configuration, fold=fold,
                         dataset_json=dataset_json, unpack_dataset=unpack_dataset,
                         device=device)
        
        # Replace logger with our extended version
        self.logger = nnUNetLoggerCLDice()
        
        # Accumulators for training dice computation
        self.train_tp_accumulator = []
        self.train_fp_accumulator = []
        self.train_fn_accumulator = []

        # =======================================================
        # MAJOR IMPROVEMENTS FOR DICE 0.19 -> 0.4+
        # =======================================================
        
        # 1. AGGRESSIVE FOREGROUND OVERSAMPLING: 67%
        # Vessels are ~5% of voxels. Need many more vessel-containing patches.
        self.oversample_foreground_percent = 0.67

        # 2. LOSS WEIGHTS
        self.weight_ce = 1.0
        self.weight_dice = 1.0
        # clDice with LINEAR WARMUP to avoid gradient instability early on
        self.weight_cldice_target = 0.5  # Final clDice weight
        self.weight_cldice = 0.0  # Start OFF, ramp up gradually
        self.cldice_ramp_start = 30   # Start ramping at epoch 30
        self.cldice_ramp_end = 80     # Full weight by epoch 80
        self.cldice_num_iter = 10  # More iterations = better skeleton approximation in 3D
        self.enable_deep_supervision = True
        
        # 3. OPTIMIZER: AdamW (better convergence than SGD for medical imaging)
        self.initial_lr = 3e-4  # AdamW sweet spot (lower than SGD's 1e-2)
        self.weight_decay = 1e-4  # Stronger regularization than SGD's 3e-5
        self.adamw_betas = (0.9, 0.999)
        
        # 4. STANDARD TRAINING PER EPOCH (batch 4 already doubles data/epoch)
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50
        
        # 5. LONGER TRAINING
        self.num_epochs = 1000  # Standard nnUNet length
        # =======================================================
        
        # Early stopping configuration — generous patience
        self.early_stopping_patience = 100
        self.early_stopping_min_epochs = 250
        self.early_stopping_counter = 0
        self.early_stopping_best_ema = None
        
        # Log trainer configuration for verification and reproducibility
        self.print_to_log_file("=" * 60)
        self.print_to_log_file("TRAINER CONFIGURATION")
        self.print_to_log_file("=" * 60)
        self.print_to_log_file(f"Trainer: {self.__class__.__name__}")
        self.print_to_log_file(f"Foreground oversampling: {self.oversample_foreground_percent * 100:.1f}%")
        self.print_to_log_file(f"Optimizer: AdamW (lr={self.initial_lr}, wd={self.weight_decay}, betas={self.adamw_betas})")
        self.print_to_log_file(f"LR schedule: CosineAnnealingLR (T_max={self.num_epochs}, eta_min=1e-7)")
        self.print_to_log_file(f"Loss weights: CE={self.weight_ce:.1f}, Dice={self.weight_dice:.1f}")
        self.print_to_log_file(f"clDice: warmup {self.cldice_ramp_start}->{self.cldice_ramp_end} epochs, target={self.weight_cldice_target}, num_iter={self.cldice_num_iter}")
        self.print_to_log_file(f"Training: {self.num_iterations_per_epoch} steps/epoch, {self.num_epochs} max epochs")
        self.print_to_log_file(f"Patch size: [128, 256, 256] (~2.4x more context than [96, 192, 192])")
        self.print_to_log_file(f"Augmentation: STRONGER rotation/scale/noise (vessel-optimized)")
        self.print_to_log_file(f"Early stopping: patience={self.early_stopping_patience}, min_epochs={self.early_stopping_min_epochs}")
        self.print_to_log_file(f"batch_dice forced to True")
        self.print_to_log_file("=" * 60)
    
    # NOTE: get_label_manager removed — uses wrong import path for nnUNet v2.1
    # and LabelManager constructor doesn't accept force_boundary_sampling.
    # Boundary sampling is not supported via this mechanism in v2.1.

    def configure_optimizers(self):
        """AdamW + CosineAnnealingLR — better convergence than SGD + PolyLR.
        
        AdamW benefits:
        - Per-parameter adaptive learning rates → handles heterogeneous gradients
          from CE (large, stable) + Dice (small, noisy) + clDice (sparse, high variance)
        - Decoupled weight decay → proper regularization independent of LR
        - Faster convergence → especially important with class imbalance
        
        CosineAnnealing benefits:
        - Smooth, gradual LR decay → no sharp drops like PolyLR
        - Matches well with clDice warmup schedule
        """
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.initial_lr,
            weight_decay=self.weight_decay,
            betas=self.adamw_betas
        )
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.num_epochs,
            eta_min=1e-7
        )
        return optimizer, lr_scheduler

    @staticmethod
    def get_training_transforms(patch_size: Union[np.ndarray, Tuple[int]],
                                rotation_for_DA: dict,
                                deep_supervision_scales: Union[List, Tuple],
                                mirror_axes: Tuple[int, ...],
                                do_dummy_2d_data_aug: bool,
                                order_resampling_data: int = 3,
                                order_resampling_seg: int = 1,
                                border_val_seg: int = -1,
                                use_mask_for_norm: List[bool] = None,
                                is_cascaded: bool = False,
                                foreground_labels: Union[Tuple[int, ...], List[int]] = None,
                                regions: List[Union[List[int], Tuple[int, ...], int]] = None,
                                ignore_label: int = None) -> AbstractTransform:
        """Stronger data augmentation tuned for thin vessel segmentation.
        
        Changes vs nnUNet defaults:
        - Rotation probability: 0.2 → 0.3 (more orientation diversity)
        - Scale probability: 0.2 → 0.3 (more scale invariance)
        - Scale range: (0.7, 1.4) → (0.65, 1.6) (wider range for vessels)
        - Gaussian noise: p=0.1 → p=0.15 (more robustness to image noise)
        - Gaussian blur: p=0.2 → p=0.25 (simulate partial volume effects)
        - Brightness: p=0.15 → p=0.20 (handle MRI intensity variation)
        - Contrast: p=0.15 → p=0.20 (handle scanner differences)
        - Gamma: stronger (more intensity augmentation)
        """
        tr_transforms = []
        if do_dummy_2d_data_aug:
            ignore_axes = (0,)
            tr_transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
            ignore_axes = None

        tr_transforms.append(SpatialTransform(
            patch_size_spatial, patch_center_dist_from_border=None,
            do_elastic_deform=False, alpha=(0, 0), sigma=(0, 0),
            do_rotation=True, angle_x=rotation_for_DA['x'], angle_y=rotation_for_DA['y'], angle_z=rotation_for_DA['z'],
            p_rot_per_axis=1,
            do_scale=True, scale=(0.65, 1.6),  # Wider range: was (0.7, 1.4)
            border_mode_data="constant", border_cval_data=0, order_data=order_resampling_data,
            border_mode_seg="constant", border_cval_seg=border_val_seg, order_seg=order_resampling_seg,
            random_crop=False,
            p_el_per_sample=0,
            p_scale_per_sample=0.3,  # Was 0.2
            p_rot_per_sample=0.3,    # Was 0.2
            independent_scale_for_each_axis=False
        ))

        if do_dummy_2d_data_aug:
            tr_transforms.append(Convert2DTo3DTransform())

        tr_transforms.append(GaussianNoiseTransform(p_per_sample=0.15))  # Was 0.1
        tr_transforms.append(GaussianBlurTransform((0.5, 1.), different_sigma_per_channel=True,
                                                   p_per_sample=0.25, p_per_channel=0.5))  # Was 0.2
        tr_transforms.append(BrightnessMultiplicativeTransform(multiplier_range=(0.70, 1.30),
                                                              p_per_sample=0.20))  # Was (0.75,1.25) p=0.15
        tr_transforms.append(ContrastAugmentationTransform(p_per_sample=0.20))  # Was 0.15
        tr_transforms.append(SimulateLowResolutionTransform(zoom_range=(0.5, 1), per_channel=True,
                                                            p_per_channel=0.5,
                                                            order_downsample=0, order_upsample=3,
                                                            p_per_sample=0.25,
                                                            ignore_axes=ignore_axes))
        tr_transforms.append(GammaTransform((0.7, 1.5), True, True, retain_stats=True, p_per_sample=0.15))  # Was 0.1
        tr_transforms.append(GammaTransform((0.7, 1.5), False, True, retain_stats=True, p_per_sample=0.3))

        if mirror_axes is not None and len(mirror_axes) > 0:
            tr_transforms.append(MirrorTransform(mirror_axes))

        if use_mask_for_norm is not None and any(use_mask_for_norm):
            tr_transforms.append(MaskTransform([i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                                               mask_idx_in_seg=0, set_outside_to=0))

        tr_transforms.append(RemoveLabelTransform(-1, 0))

        if is_cascaded:
            assert foreground_labels is not None, 'We need foreground_labels for cascade augmentations'
            tr_transforms.append(MoveSegAsOneHotToData(1, foreground_labels, 'seg', 'data'))
            tr_transforms.append(ApplyRandomBinaryOperatorTransform(
                channel_idx=list(range(-len(foreground_labels), 0)),
                p_per_sample=0.4, key="data", strel_size=(1, 8), p_per_label=1))
            tr_transforms.append(
                RemoveRandomConnectedComponentFromOneHotEncodingTransform(
                    channel_idx=list(range(-len(foreground_labels), 0)),
                    key="data", p_per_sample=0.2, fill_with_other_class_p=0,
                    dont_do_if_covers_more_than_x_percent=0.15))

        tr_transforms.append(RenameTransform('seg', 'target', True))

        if regions is not None:
            tr_transforms.append(ConvertSegmentationToRegionsTransform(
                list(regions) + [ignore_label] if ignore_label is not None else regions,
                'target', 'target'))

        if deep_supervision_scales is not None:
            tr_transforms.append(DownsampleSegForDSTransform2(deep_supervision_scales, 0,
                                                              input_key='target', output_key='target'))
        tr_transforms.append(NumpyToTensor(['data', 'target'], 'float'))
        tr_transforms = Compose(tr_transforms)
        return tr_transforms

    def _build_loss(self):
        """
        Build combined CE + Dice + clDice loss.
        
        Key tuning decisions:
        - CE class weight CAPPED at 8.0 (dataset.json may have ~20, which is too aggressive
          and causes over-prediction of vessel voxels, tanking precision)
        - batch_dice forced to True for stable gradients with small batch + class imbalance
        - clDice enabled (weight=0.5) for topology preservation in thin vessels
        """
        if self.label_manager.has_regions:
            raise NotImplementedError("clDice loss not implemented for region-based training")
        
        # Load class weights from dataset.json if available, but CAP at max_ce_weight
        ce_kwargs = {}
        max_ce_weight = 5.0  # Cap vessel weight — original 19.9x is way too aggressive
        class_weights = self.dataset_json.get('class_weights', None)
        
        if class_weights is not None:
            # Validate format
            if not isinstance(class_weights, (list, tuple)) or len(class_weights) != 2:
                self.print_to_log_file(f"WARNING: Invalid class_weights format in dataset.json (expected list of 2 values, got {class_weights})")
                self.print_to_log_file("Using unweighted CE loss")
            else:
                # Cap the vessel class weight to avoid over-prediction
                capped_weights = [class_weights[0], min(class_weights[1], max_ce_weight)]
                if class_weights[1] > max_ce_weight:
                    self.print_to_log_file(f"CE class weight capped: {class_weights[1]:.2f} -> {max_ce_weight:.1f}")
                weight_tensor = torch.tensor(capped_weights, device=self.device, dtype=torch.float32)
                ce_kwargs['weight'] = weight_tensor
                self.print_to_log_file(f"Using class weights for CE loss: {capped_weights}")
                self.print_to_log_file(f"  Background: {capped_weights[0]:.4f}, Vessel: {capped_weights[1]:.4f}")
        else:
            self.print_to_log_file("No class weights found in dataset.json - using unweighted CE loss")
        
        # Force batch_dice=True for stable gradients with class imbalance + small batch
        use_batch_dice = True
        self.print_to_log_file(f"batch_dice forced to True (was {self.configuration_manager.batch_dice} in plans)")
        
        # Create the combined loss
        loss = DC_and_clDice_loss(
            soft_dice_kwargs={
                'batch_dice': use_batch_dice,
                'smooth': 1e-5,
                'do_bg': False,
                'ddp': self.is_ddp
            },
            cldice_kwargs={
                'batch_dice': use_batch_dice,
                'smooth': 1e-5,
                'do_bg': False,
                'num_iter': self.cldice_num_iter
            },
            ce_kwargs=ce_kwargs,
            weight_ce=self.weight_ce,
            weight_dice=self.weight_dice,
            weight_cldice=self.weight_cldice,
            ignore_label=self.label_manager.ignore_label
        )
        
        # Wrap with deep supervision if enabled
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0  # Don't use lowest resolution
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        
        return loss
    
    def on_train_epoch_start(self):
        """Reset accumulators and update clDice warmup."""
        super().on_train_epoch_start()
        self.train_tp_accumulator = []
        self.train_fp_accumulator = []
        self.train_fn_accumulator = []
        
        # clDice linear warmup
        if self.current_epoch < self.cldice_ramp_start:
            current_cldice_weight = 0.0
        elif self.current_epoch < self.cldice_ramp_end:
            progress = (self.current_epoch - self.cldice_ramp_start) / (self.cldice_ramp_end - self.cldice_ramp_start)
            current_cldice_weight = self.weight_cldice_target * progress
        else:
            current_cldice_weight = self.weight_cldice_target
        
        # Update the loss weight (access inner loss if wrapped in DeepSupervisionWrapper)
        if hasattr(self.loss, 'loss'):
            # DeepSupervisionWrapper
            self.loss.loss.weight_cldice = current_cldice_weight
        elif hasattr(self.loss, 'weight_cldice'):
            self.loss.weight_cldice = current_cldice_weight
        
        if self.current_epoch == self.cldice_ramp_start:
            self.print_to_log_file(f"clDice warmup STARTING (epoch {self.current_epoch})")
        if self.current_epoch == self.cldice_ramp_end:
            self.print_to_log_file(f"clDice FULLY ACTIVE at weight={self.weight_cldice_target}")
        elif self.current_epoch > self.cldice_ramp_start and self.current_epoch < self.cldice_ramp_end and self.current_epoch % 10 == 0:
            self.print_to_log_file(f"clDice weight: {current_cldice_weight:.3f}")
    
    def train_step(self, batch: dict) -> dict:
        """Train step with pseudo dice computation for monitoring."""
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            l = self.loss(output, target)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)  # Tighter clipping for AdamW
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)  # Tighter clipping for AdamW
            self.optimizer.step()
        
        # Compute pseudo dice stats for training monitoring
        with torch.no_grad():
            if self.enable_deep_supervision:
                output_for_dice = output[0]
                target_for_dice = target[0]
            else:
                output_for_dice = output
                target_for_dice = target
            
            axes = [0] + list(range(2, output_for_dice.ndim))
            
            if self.label_manager.has_regions:
                predicted_segmentation_onehot = (torch.sigmoid(output_for_dice) > 0.5).long()
            else:
                output_seg = output_for_dice.argmax(1)[:, None]
                predicted_segmentation_onehot = torch.zeros(output_for_dice.shape, device=output_for_dice.device, dtype=torch.float32)
                predicted_segmentation_onehot.scatter_(1, output_seg, 1)
                del output_seg
            
            if self.label_manager.has_ignore_label:
                if not self.label_manager.has_regions:
                    mask = (target_for_dice != self.label_manager.ignore_label).float()
                    target_for_dice = target_for_dice.clone()
                    target_for_dice[target_for_dice == self.label_manager.ignore_label] = 0
                else:
                    if target_for_dice.dtype == torch.bool:
                        mask = ~target_for_dice[:, -1:]
                    else:
                        mask = 1 - target_for_dice[:, -1:]
                    target_for_dice = target_for_dice[:, :-1]
            else:
                mask = None
            
            tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target_for_dice, axes=axes, mask=mask)
            
            tp_hard = tp.detach().cpu().numpy()
            fp_hard = fp.detach().cpu().numpy()
            fn_hard = fn.detach().cpu().numpy()
            
            if not self.label_manager.has_regions:
                tp_hard = tp_hard[1:]
                fp_hard = fp_hard[1:]
                fn_hard = fn_hard[1:]
            
            self.train_tp_accumulator.append(tp_hard)
            self.train_fp_accumulator.append(fp_hard)
            self.train_fn_accumulator.append(fn_hard)
        
        return {'loss': l.detach().cpu().numpy()}
    
    def on_train_epoch_end(self, train_outputs: List[dict]):
        """Log train losses and compute training pseudo dice."""
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            losses_tr = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(losses_tr, outputs['loss'])
            loss_here = np.vstack(losses_tr).mean()
        else:
            loss_here = np.mean(outputs['loss'])

        self.logger.log('train_losses', loss_here, self.current_epoch)
        
        # Compute training pseudo dice from accumulated TP/FP/FN
        if len(self.train_tp_accumulator) > 0:
            tp = np.sum(np.vstack(self.train_tp_accumulator), axis=0)
            fp = np.sum(np.vstack(self.train_fp_accumulator), axis=0)
            fn = np.sum(np.vstack(self.train_fn_accumulator), axis=0)
            
            if self.is_ddp:
                world_size = dist.get_world_size()
                
                tps = [None for _ in range(world_size)]
                dist.all_gather_object(tps, tp)
                tp = np.vstack([i[None] for i in tps]).sum(0)
                
                fps = [None for _ in range(world_size)]
                dist.all_gather_object(fps, fp)
                fp = np.vstack([i[None] for i in fps]).sum(0)
                
                fns = [None for _ in range(world_size)]
                dist.all_gather_object(fns, fn)
                fn = np.vstack([i[None] for i in fns]).sum(0)
            
            train_dc_per_class = [2 * i / (2 * i + j + k + 1e-8) for i, j, k in zip(tp, fp, fn)]
            train_mean_fg_dice = float(np.nanmean(train_dc_per_class))
        else:
            train_mean_fg_dice = 0.0
            train_dc_per_class = [0.0]
        
        self.logger.log('train_pseudo_dice', train_mean_fg_dice, self.current_epoch)
        self.logger.log('train_dice_per_class', train_dc_per_class, self.current_epoch)
    
    def on_epoch_end(self):
        """
        Extended epoch end with generalization gap detection.
        
        This method handles:
        - Logging epoch_end_timestamps
        - Printing all metrics including train pseudo dice
        - Detecting generalization gap (overfitting warning)
        - Checkpointing (best, periodic, final)
        - Plotting progress
        - Incrementing epoch counter (CRITICAL!)
        """
        # Log epoch end timestamp
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)
        
        # Get metrics for logging
        train_loss = self.logger.my_fantastic_logging['train_losses'][-1]
        val_loss = self.logger.my_fantastic_logging['val_losses'][-1]
        val_dice = self.logger.my_fantastic_logging['mean_fg_dice'][-1]
        train_dice = self.logger.my_fantastic_logging['train_pseudo_dice'][-1]
        dice_per_class = self.logger.my_fantastic_logging['dice_per_class_or_region'][-1]
        
        # Print standard metrics
        self.print_to_log_file(f'train_loss: {np.round(train_loss, decimals=4)}')
        self.print_to_log_file(f'val_loss: {np.round(val_loss, decimals=4)}')
        self.print_to_log_file(f'train_pseudo_dice: {np.round(train_dice, decimals=4)}')
        self.print_to_log_file(f'val_pseudo_dice: {np.round(val_dice, decimals=4)}')
        self.print_to_log_file(f'Pseudo dice (val) per class: {[np.round(i, decimals=4) for i in dice_per_class]}')
        
        # Warn about generalization gap (overfitting indicator)
        gap = train_dice - val_dice
        if gap > 0.1:
            self.print_to_log_file(f'⚠️  Generalization gap: {np.round(gap, decimals=4)} (possible overfitting to pseudo-labels)')
        
        # Print epoch time
        epoch_time = self.logger.my_fantastic_logging['epoch_end_timestamps'][-1] - \
                     self.logger.my_fantastic_logging['epoch_start_timestamps'][-1]
        self.print_to_log_file(f"Epoch time: {np.round(epoch_time, decimals=2)} s")
        
        # Handle checkpointing - save best model based on EMA dice
        if self._best_ema is None or self.logger.my_fantastic_logging['ema_fg_dice'][-1] > self._best_ema:
            self._best_ema = self.logger.my_fantastic_logging['ema_fg_dice'][-1]
            self.print_to_log_file(f"Yayy! New best EMA pseudo Dice: {np.round(self._best_ema, decimals=4)}")
            self.save_checkpoint(join(self.output_folder, "checkpoint_best.pth"))

        # Plot progress
        if self.local_rank == 0:
            self.logger.plot_progress_png(self.output_folder)

        # Periodic checkpointing
        if (self.current_epoch + 1) % self.save_every == 0 and self.current_epoch != (self.num_epochs - 1):
            self.save_checkpoint(join(self.output_folder, "checkpoint_latest.pth"))

        # Early stopping check (only after min_epochs)
        early_stopped = False
        if self.current_epoch >= self.early_stopping_min_epochs:
            current_ema = self.logger.my_fantastic_logging['ema_fg_dice'][-1]
            
            if self.early_stopping_best_ema is None or current_ema > self.early_stopping_best_ema:
                self.early_stopping_best_ema = current_ema
                self.early_stopping_counter = 0
            else:
                self.early_stopping_counter += 1
                self.print_to_log_file(f"Early stopping counter: {self.early_stopping_counter}/{self.early_stopping_patience}")
                
                if self.early_stopping_counter >= self.early_stopping_patience:
                    self.print_to_log_file(f"\n{'='*60}")
                    self.print_to_log_file(f"EARLY STOPPING TRIGGERED at epoch {self.current_epoch}")
                    self.print_to_log_file(f"No improvement for {self.early_stopping_patience} epochs")
                    self.print_to_log_file(f"Best EMA Dice: {self.early_stopping_best_ema:.4f}")
                    self.print_to_log_file(f"Best model saved at: checkpoint_best.pth")
                    self.print_to_log_file(f"{'='*60}\n")
                    # Save final state before stopping
                    self.save_checkpoint(join(self.output_folder, "checkpoint_final.pth"))
                    if self.local_rank == 0:
                        self.logger.plot_progress_png(self.output_folder)
                    # Set epoch to end training loop
                    self.current_epoch = self.num_epochs
                    early_stopped = True

        # Final checkpoint (only if reached final epoch normally, not via early stopping)
        if not early_stopped and self.current_epoch == self.num_epochs - 1:
            self.save_checkpoint(join(self.output_folder, "checkpoint_final.pth"))
            if self.local_rank == 0:
                self.logger.plot_progress_png(self.output_folder)
        
        # CRITICAL: Increment epoch counter (skip if early stopped, already set to num_epochs)
        if not early_stopped:
            self.current_epoch += 1
