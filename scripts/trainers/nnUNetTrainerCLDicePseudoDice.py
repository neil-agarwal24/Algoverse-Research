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

# Import clDice loss - try nnunetv2 package first, fallback to local
try:
    from nnunetv2.training.loss.soft_cldice_loss import SoftclDiceLoss, DC_and_clDice_loss
except ImportError:
    # Fallback for development - when running from scripts/trainers/
    import os
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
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
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        
        # Replace logger with our extended version
        self.logger = nnUNetLoggerCLDice()
        
        # Accumulators for training dice computation
        self.train_tp_accumulator = []
        self.train_fp_accumulator = []
        self.train_fn_accumulator = []

        # =======================================================
        # MENTOR'S PLAN IMPLEMENTATION:
        # =======================================================
        
        # 1. LESION-AWARE SAMPLING: Set to 50% (0.50)
        # Ensures small vessels aren't missed while 50% stays random to avoid overfitting.
        self.oversample_foreground_percent = 0.50

        # 2. BOUNDARY-AWARE SAMPLING (not loss):
        # Biases patch sampling toward vessel boundaries where segmentation is hardest.
        # Implemented via force_boundary_sampling=True in get_label_manager()
        self.weight_ce = 1.0
        self.weight_dice = 1.0
        self.weight_cldice = 0.5  # clDice for topology-preserving vessel segmentation
        self.cldice_num_iter = 5  # Soft-skeleton iterations for clDice
        # =======================================================
        
        # Early stopping configuration
        self.early_stopping_patience = 50 
        self.early_stopping_min_epochs = 200 
        self.early_stopping_counter = 0
        self.early_stopping_best_ema = None
        
        # Log trainer configuration for verification and reproducibility
        self.print_to_log_file("=" * 60)
        self.print_to_log_file("TRAINER CONFIGURATION")
        self.print_to_log_file("=" * 60)
        self.print_to_log_file(f"Trainer: {self.__class__.__name__}")
        self.print_to_log_file(f"Foreground oversampling: {self.oversample_foreground_percent * 100:.1f}%")
        self.print_to_log_file(f"Boundary-aware sampling: Enabled (via force_boundary_sampling=True)")
        self.print_to_log_file(f"Loss weights: CE={self.weight_ce:.1f}, Dice={self.weight_dice:.1f}, clDice={self.weight_cldice:.1f}")
        if self.weight_cldice > 0:
            self.print_to_log_file(f"clDice iterations: {self.cldice_num_iter}")
        else:
            self.print_to_log_file(f"clDice: DISABLED (weight=0.0)")
        self.print_to_log_file(f"Early stopping: patience={self.early_stopping_patience}, min_epochs={self.early_stopping_min_epochs}")
        self.print_to_log_file("=" * 60)
    
    def get_label_manager(self):
        from nnunetv2.imageio.label_manager import LabelManager
        # This tells nnU-Net to treat the boundaries as the "Area of Interest"
        return LabelManager(self.label_manager.label_dict, 
                            self.label_manager.has_ignore_label,
                            self.label_manager.ignore_label,
                            force_boundary_sampling=True) # <--- This is Boundary Sampling

    def _build_loss(self):
        """
        Build combined CE + Dice loss (clDice disabled via weight=0).
        Optionally uses class weights for CE loss if present in dataset.json.
        """
        if self.label_manager.has_regions:
            raise NotImplementedError("clDice loss not implemented for region-based training")
        
        # Load class weights from dataset.json if available
        ce_kwargs = {}
        class_weights = self.dataset_json.get('class_weights', None)
        
        if class_weights is not None:
            # Validate format
            if not isinstance(class_weights, (list, tuple)) or len(class_weights) != 2:
                self.print_to_log_file(f"WARNING: Invalid class_weights format in dataset.json (expected list of 2 values, got {class_weights})")
                self.print_to_log_file("Using unweighted CE loss")
            else:
                # Convert to tensor on correct device and dtype
                weight_tensor = torch.tensor(class_weights, device=self.device, dtype=torch.float32)
                ce_kwargs['weight'] = weight_tensor
                self.print_to_log_file(f"Using class weights for CE loss: {class_weights}")
                self.print_to_log_file(f"  Background: {class_weights[0]:.4f}, Vessel: {class_weights[1]:.4f}")
        else:
            self.print_to_log_file("No class weights found in dataset.json - using unweighted CE loss")
        
        # Create the combined loss
        loss = DC_and_clDice_loss(
            soft_dice_kwargs={
                'batch_dice': self.configuration_manager.batch_dice,
                'smooth': 1e-5,
                'do_bg': False,
                'ddp': self.is_ddp
            },
            cldice_kwargs={
                'batch_dice': self.configuration_manager.batch_dice,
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
    
    def validation_step(self, batch: dict) -> dict:
        """Override to fix deep-supervision indexing for validation.

        Base nnUNetTrainer.validation_step always does output=output[0],
        assuming deep supervision. When deep supervision is disabled,
        output is a single tensor and [0] selects the first batch sample
        instead of the first scale — breaking all validation metrics.
        """
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target)

        # Only index into list if deep supervision is on
        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        axes = [0] + list(range(2, len(output.shape)))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            output_seg = output.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                target[target == self.label_manager.ignore_label] = 0
            else:
                mask = 1 - target[:, -1:]
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}

    def on_train_epoch_start(self):
        """Reset accumulators at the start of each training epoch."""
        super().on_train_epoch_start()
        self.train_tp_accumulator = []
        self.train_fp_accumulator = []
        self.train_fn_accumulator = []
    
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
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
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
