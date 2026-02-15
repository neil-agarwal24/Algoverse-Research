"""
Custom nnUNet Trainer that logs training pseudo dice in addition to validation metrics.

This trainer extends the default nnUNetTrainer to:
1. Compute pseudo dice on training batches (not just validation)
2. Log both train_pseudo_dice and val_pseudo_dice for comparison
3. Help detect overfitting to noisy pseudo-labels

Usage:
    nnUNetv2_train DATASET CONFIG FOLD -tr nnUNetTrainerPseudoDice

The trainer logs:
- train_losses: Training loss per epoch
- val_losses: Validation loss per epoch  
- mean_fg_dice: Validation foreground dice (same as default)
- train_pseudo_dice: Training foreground dice (NEW)
- ema_fg_dice: Exponential moving average of validation dice

Useful for:
- Detecting overfitting: train_pseudo_dice >> val_dice indicates overfitting
- Monitoring learning: Both should increase together initially
- Label noise: High train dice with stagnant val dice suggests fitting to label noise
"""

import numpy as np
import torch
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
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.helpers import dummy_context
from torch import autocast
from torch import distributed as dist


class nnUNetLoggerPseudoDice(nnUNetLogger):
    """
    Extended logger that supports training pseudo dice metrics.
    """
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        # Add our custom keys
        self.my_fantastic_logging['train_pseudo_dice'] = list()
        self.my_fantastic_logging['train_dice_per_class'] = list()
    
    def plot_progress_png(self, output_folder):
        """
        Extended plotting that shows both train and val pseudo dice.
        """
        epoch = min([len(i) for i in self.my_fantastic_logging.values()]) - 1
        sns.set(font_scale=2.5)
        fig, ax_all = plt.subplots(4, 1, figsize=(30, 72))
        
        x_values = list(range(epoch + 1))
        
        # Plot 1: Losses
        ax = ax_all[0]
        ax.plot(x_values, self.my_fantastic_logging['train_losses'][:epoch + 1], 
                color='b', ls='-', label="loss_tr", linewidth=4)
        ax.plot(x_values, self.my_fantastic_logging['val_losses'][:epoch + 1], 
                color='r', ls='-', label="loss_val", linewidth=4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(loc=(0, 1))
        ax.set_title("Training and Validation Loss")
        
        # Plot 2: Pseudo Dice (train vs val) - THE KEY NEW PLOT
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
        ax.set_title("Learning Rate Schedule")
        
        plt.tight_layout()
        fig.savefig(join(output_folder, "progress.png"))
        plt.close()


class nnUNetTrainerPseudoDice(nnUNetTrainer):
    """
    nnUNet trainer that logs training pseudo dice alongside validation metrics.
    
    This helps monitor:
    - Overfitting to pseudo-labels (train dice >> val dice)
    - Generalization gap over training
    - Learning dynamics on noisy labels
    """
    
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # Call parent with explicit args (not *args/**kwargs to avoid KeyError)
        super().__init__(plans, configuration, fold, dataset_json, device)
        
        # Replace logger with our extended version
        self.logger = nnUNetLoggerPseudoDice()
        
        # Accumulators for training dice
        self.train_tp_accumulator = []
        self.train_fp_accumulator = []
        self.train_fn_accumulator = []
    
    def _build_loss(self):
        """
        Build loss with optional class weighting support.
        Loads class weights from dataset.json if available.
        """
        # Load class weights from dataset.json if available
        class_weights = self.dataset_json.get('class_weights', None)
        
        if class_weights is not None and isinstance(class_weights, (list, tuple)) and len(class_weights) == 2:
            # Valid class weights found
            self.print_to_log_file(f"Using class weights for CE loss: {class_weights}")
            self.print_to_log_file(f"  Background: {class_weights[0]:.4f}, Vessel: {class_weights[1]:.4f}")
            
            # Import necessary components
            from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
            from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
            import numpy as np
            
            # Convert weights to tensor
            weight_tensor = torch.tensor(class_weights, device=self.device, dtype=torch.float32)
            
            # Build loss with class weights
            if self.label_manager.has_regions:
                loss = DC_and_CE_loss(
                    {'batch_dice': self.configuration_manager.batch_dice,
                     'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                    {'weight': weight_tensor},
                    ignore_label=self.label_manager.ignore_label
                )
            else:
                loss = DC_and_CE_loss(
                    {'batch_dice': self.configuration_manager.batch_dice,
                     'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp},
                    {'weight': weight_tensor},
                    ignore_label=self.label_manager.ignore_label
                )
            
            # Wrap with deep supervision if enabled
            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                weights[-1] = 0
                weights = weights / weights.sum()
                loss = DeepSupervisionWrapper(loss, weights)
            
            return loss
        else:
            if class_weights is not None:
                self.print_to_log_file(f"WARNING: Invalid class_weights format: {class_weights}")
            self.print_to_log_file("Using unweighted CE loss")
            return super()._build_loss()
    
    def on_train_epoch_start(self):
        """Reset accumulators at the start of each training epoch."""
        super().on_train_epoch_start()
        self.train_tp_accumulator = []
        self.train_fp_accumulator = []
        self.train_fn_accumulator = []
    
    def train_step(self, batch: dict) -> dict:
        """
        Modified train_step that also computes TP/FP/FN for pseudo dice calculation.
        """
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
        
        # Compute pseudo dice stats (without gradients)
        with torch.no_grad():
            # Handle deep supervision - use highest resolution output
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
            
            # Handle ignore label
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
                # Remove background class
                tp_hard = tp_hard[1:]
                fp_hard = fp_hard[1:]
                fn_hard = fn_hard[1:]
            
            # Accumulate for epoch-level computation
            self.train_tp_accumulator.append(tp_hard)
            self.train_fp_accumulator.append(fp_hard)
            self.train_fn_accumulator.append(fn_hard)
        
        return {'loss': l.detach().cpu().numpy()}
    
    def on_train_epoch_end(self, train_outputs: List[dict]):
        """
        Modified on_train_epoch_end that also computes and logs training pseudo dice.
        """
        # Log train losses (same as parent)
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            losses_tr = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(losses_tr, outputs['loss'])
            loss_here = np.vstack(losses_tr).mean()
        else:
            loss_here = np.mean(outputs['loss'])

        self.logger.log('train_losses', loss_here, self.current_epoch)
        
        # Compute training pseudo dice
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
            
            # Compute dice: 2*TP / (2*TP + FP + FN)
            train_dc_per_class = [2 * i / (2 * i + j + k + 1e-8) for i, j, k in zip(tp, fp, fn)]
            train_mean_fg_dice = float(np.nanmean(train_dc_per_class))
        else:
            train_mean_fg_dice = 0.0
            train_dc_per_class = [0.0]
        
        # Log training pseudo dice
        self.logger.log('train_pseudo_dice', train_mean_fg_dice, self.current_epoch)
        self.logger.log('train_dice_per_class', train_dc_per_class, self.current_epoch)
    
    def on_epoch_end(self):
        """
        Extended to print training pseudo dice and detect overfitting.
        """
        self.logger.log('epoch_end_timestamps', time(), self.current_epoch)
        
        # Get logged values
        train_loss = self.logger.my_fantastic_logging['train_losses'][-1]
        val_loss = self.logger.my_fantastic_logging['val_losses'][-1]
        val_dice = self.logger.my_fantastic_logging['mean_fg_dice'][-1]
        train_dice = self.logger.my_fantastic_logging['train_pseudo_dice'][-1]
        dice_per_class = self.logger.my_fantastic_logging['dice_per_class_or_region'][-1]
        
        # Print summary
        self.print_to_log_file(f'train_loss: {np.round(train_loss, decimals=4)}')
        self.print_to_log_file(f'val_loss: {np.round(val_loss, decimals=4)}')
        self.print_to_log_file(f'train_pseudo_dice: {np.round(train_dice, decimals=4)}')
        self.print_to_log_file(f'val_pseudo_dice: {np.round(val_dice, decimals=4)}')
        self.print_to_log_file(f'Pseudo dice (val) per class: {[np.round(i, decimals=4) for i in dice_per_class]}')
        
        # Generalization gap warning
        gap = train_dice - val_dice
        if gap > 0.1:
            self.print_to_log_file(f'⚠️  Generalization gap: {np.round(gap, decimals=4)} (possible overfitting)')
        
        epoch_time = self.logger.my_fantastic_logging['epoch_end_timestamps'][-1] - \
                     self.logger.my_fantastic_logging['epoch_start_timestamps'][-1]
        self.print_to_log_file(f"Epoch time: {np.round(epoch_time, decimals=2)} s")
        
        # Best checkpoint handling
        if self._best_ema is None or self.logger.my_fantastic_logging['ema_fg_dice'][-1] > self._best_ema:
            self._best_ema = self.logger.my_fantastic_logging['ema_fg_dice'][-1]
            self.print_to_log_file(f"New best EMA pseudo Dice: {np.round(self._best_ema, decimals=4)}")
            self.save_checkpoint(join(self.output_folder, "checkpoint_best.pth"))

        if self.local_rank == 0:
            self.logger.plot_progress_png(self.output_folder)

        # Periodic checkpoint
        if (self.current_epoch + 1) % self.save_every == 0 and self.current_epoch != (self.num_epochs - 1):
            self.save_checkpoint(join(self.output_folder, "checkpoint_latest.pth"))

        # Final checkpoint
        if self.current_epoch == self.num_epochs - 1:
            self.save_checkpoint(join(self.output_folder, "checkpoint_final.pth"))
            if self.local_rank == 0:
                self.logger.plot_progress_png(self.output_folder)
