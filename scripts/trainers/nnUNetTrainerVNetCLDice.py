"""
V-Net Trainer with clDice Loss for nnU-Net v2

Combines V-Net architecture with the same loss functions, early stopping,
boundary sampling, and class-weight support as nnUNetTrainerCLDicePseudoDice.

Key differences from nnUNetTrainerCLDicePseudoDice:
- Uses V-Net architecture (overrides build_network_architecture)
- Deep supervision DISABLED (V-Net has no multi-scale decoder outputs)
- Loss is NOT wrapped with DeepSupervisionWrapper
- Max epochs: 200 (configurable, for quicker comparison runs)

Everything else is inherited from your existing CLDicePseudoDice trainer:
- 50% foreground oversampling
- Boundary-aware patch sampling
- Class-weight-aware CE loss from dataset.json
- Training pseudo dice monitoring
- Early stopping (patience=50, min_epochs=200)
- Generalization gap detection
- Gradient clipping at 12

Usage:
    nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainerVNetCLDice -p nnUNetResEncUNetPlans

    The -p flag points to existing plans for patch size/spacing.
    The architecture section in plans is IGNORED because
    build_network_architecture() is overridden.

Results will be saved to:
    nnUNet_results/DatasetXXX/nnUNetTrainerVNetCLDice__PLANS__3d_fullres/fold_X/
"""

import numpy as np
import torch
from torch import nn
from torch import autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# Import V-Net architecture
try:
    from .vnet_nnunet import VNetForNNUNet
except ImportError:
    # Fallback: when running from scripts/trainers/ or nnunetv2 variants directory
    import os
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    from vnet_nnunet import VNetForNNUNet

# Import existing CLDicePseudoDice trainer (parent class)
try:
    from .nnUNetTrainerCLDicePseudoDice import nnUNetTrainerCLDicePseudoDice
except ImportError:
    import os
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    from nnUNetTrainerCLDicePseudoDice import nnUNetTrainerCLDicePseudoDice

# Import clDice loss (same import chain as parent)
try:
    from nnunetv2.training.loss.soft_cldice_loss import DC_and_clDice_loss
except ImportError:
    try:
        from .soft_cldice_loss import DC_and_clDice_loss
    except ImportError:
        from soft_cldice_loss import DC_and_clDice_loss


class nnUNetTrainerVNetCLDice(nnUNetTrainerCLDicePseudoDice):
    """
    V-Net trainer inheriting from nnUNetTrainerCLDicePseudoDice.

    Inherits:
        - clDice + CE + Dice loss with class weights
        - 50% foreground oversampling
        - Boundary-aware patch sampling
        - Training pseudo dice logging
        - Early stopping (patience=50, min_epochs=200)
        - Generalization gap detection
        - Gradient clipping at 12

    Overrides:
        - build_network_architecture() -> V-Net instead of ResEncUNet
        - set_deep_supervision_enabled() -> no-op (V-Net has no deep supervision)
        - _build_loss() -> same loss but WITHOUT DeepSupervisionWrapper
        - num_epochs -> 200 (configurable for quicker comparison)
    """

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):
        # Call parent init (sets up logger, loss weights, early stopping, etc.)
        super().__init__(plans=plans, configuration=configuration, fold=fold, dataset_json=dataset_json, unpack_dataset=unpack_dataset, device=device)

        # ---- V-Net specific overrides ----

        # Disable deep supervision (V-Net doesn't support multi-scale outputs)
        self.enable_deep_supervision = False

        # ---- Optimizer: AdamW (V-Net was designed for Adam, not SGD) ----
        self.initial_lr = 3e-4
        self.weight_decay = 1e-4
        self.adamw_betas = (0.9, 0.999)

        # ---- bf16 instead of fp16 (prevents NaN from fp16 overflow) ----
        # GH200 supports bf16 natively; bf16 max = 3.4e38 vs fp16 max = 65504
        self.grad_scaler = None  # Disable fp16 GradScaler

        # ---- clDice gradual ramp: OFF for first N epochs, then linear ramp ----
        # Avoids gradient explosion from sudden clDice activation
        self.cldice_ramp_start = 50      # epoch to begin ramping clDice
        self.cldice_ramp_end = 100       # epoch at which clDice reaches full weight
        self.weight_cldice_target = 0.5  # Final clDice weight
        self.weight_cldice = 0.0         # Start with clDice OFF

        # Set max epochs high enough for early stopping to work
        self.num_epochs = 500

        # Log V-Net specific configuration
        self.print_to_log_file("")
        self.print_to_log_file("=" * 60)
        self.print_to_log_file("V-NET CONFIGURATION")
        self.print_to_log_file("=" * 60)
        self.print_to_log_file(f"Architecture: V-Net (Milletari 2016)")
        self.print_to_log_file(f"  Encoder stages: 16 -> 32 -> 64 -> 128 -> 256")
        self.print_to_log_file(f"  Decoder stages: 256 -> 128 -> 64 -> 32 -> num_classes")
        self.print_to_log_file(f"  Activation: ELU")
        self.print_to_log_file(f"  Normalization: InstanceNorm3d")
        self.print_to_log_file(f"  Downsampling: stride-2 conv (4 levels)")
        self.print_to_log_file(f"  Upsampling: stride-2 transposed conv")
        self.print_to_log_file(f"Deep supervision: DISABLED")
        self.print_to_log_file(f"Optimizer: AdamW (lr={self.initial_lr}, wd={self.weight_decay}, betas={self.adamw_betas})")
        self.print_to_log_file(f"Precision: bf16 autocast (NO fp16 GradScaler)")
        self.print_to_log_file(f"Grad clip: 1.0 (tight, NaN-safe)")
        self.print_to_log_file(f"LR schedule: CosineAnnealingLR (T_max={self.num_epochs}, no restarts)")
        self.print_to_log_file(f"clDice ramp: OFF epochs 0-{self.cldice_ramp_start - 1}, "
                               f"linear ramp {self.cldice_ramp_start}-{self.cldice_ramp_end} "
                               f"(0.0 -> {self.weight_cldice_target})")
        self.print_to_log_file(f"Max epochs: {self.num_epochs} (early stopping active)")
        self.print_to_log_file(f"Early stopping: patience={self.early_stopping_patience}, "
                               f"min_epochs={self.early_stopping_min_epochs}")
        self.print_to_log_file(f"  Earliest stop: epoch {self.early_stopping_min_epochs}")
        self.print_to_log_file(f"  Latest stop: epoch {self.early_stopping_min_epochs + self.early_stopping_patience}")
        self.print_to_log_file("=" * 60)
        self.print_to_log_file("")

    def configure_optimizers(self):
        """AdamW + CosineAnnealingLR (smooth decay, NO restarts).

        V-Net (5x5x5 convs, 45.6M params) benefits from Adam's per-parameter
        adaptive learning rates. Smooth cosine decay avoids the LR spike that
        caused NaN when combined with clDice activation.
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
            eta_min=1e-6
        )
        return optimizer, lr_scheduler

    def on_train_epoch_start(self):
        """Gradually ramp clDice weight from 0 to target over ramp period.

        Epochs 0 to cldice_ramp_start-1: clDice OFF (CE+Dice only)
        Epochs cldice_ramp_start to cldice_ramp_end: linear ramp 0 -> target
        Epochs cldice_ramp_end+: full clDice weight

        This prevents gradient explosion from sudden clDice activation.
        """
        super().on_train_epoch_start()

        if self.cldice_ramp_start <= self.current_epoch <= self.cldice_ramp_end:
            progress = (self.current_epoch - self.cldice_ramp_start) / (self.cldice_ramp_end - self.cldice_ramp_start)
            new_weight = self.weight_cldice_target * progress
            self.loss.weight_cldice = new_weight
            if self.current_epoch == self.cldice_ramp_start:
                self.print_to_log_file(f"")
                self.print_to_log_file(f"{'=' * 60}")
                self.print_to_log_file(f"clDice RAMP STARTED at epoch {self.current_epoch}")
                self.print_to_log_file(f"  Ramping from 0.0 -> {self.weight_cldice_target} over "
                                       f"{self.cldice_ramp_end - self.cldice_ramp_start} epochs")
                self.print_to_log_file(f"{'=' * 60}")
                self.print_to_log_file(f"")
            elif self.current_epoch % 10 == 0:
                self.print_to_log_file(f"  clDice weight: {new_weight:.3f}")
        elif self.current_epoch == self.cldice_ramp_end + 1:
            self.loss.weight_cldice = self.weight_cldice_target
            self.print_to_log_file(f"")
            self.print_to_log_file(f"{'=' * 60}")
            self.print_to_log_file(f"clDice FULLY ACTIVE at epoch {self.current_epoch}")
            self.print_to_log_file(f"  weight_cldice: {self.weight_cldice_target}")
            self.print_to_log_file(f"{'=' * 60}")
            self.print_to_log_file(f"")

    def train_step(self, batch: dict) -> dict:
        """NaN-safe train step with bf16 autocast and tight gradient clipping.

        Key differences from parent:
        - bf16 autocast (max 3.4e38) instead of fp16 (max 65504)
        - Grad clip 1.0 (vs 12)
        - NaN detection: skips weight update if loss is NaN/Inf
        """
        from nnunetv2.training.loss.dice import get_tp_fp_fn_tn

        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        # bf16 autocast — same speed as fp16 on GH200 but with fp32-like dynamic range
        with autocast(self.device.type, enabled=True, dtype=torch.bfloat16) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            l = self.loss(output, target)

        # NaN guard: if loss is NaN/Inf, skip this batch entirely
        if not torch.isfinite(l):
            self.print_to_log_file(f"WARNING: NaN/Inf loss detected at epoch {self.current_epoch}, skipping batch")
            self.optimizer.zero_grad(set_to_none=True)
            # Still need to return valid dict
            return {'loss': float('nan')}

        # No GradScaler needed for bf16
        l.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()

        # Compute pseudo dice stats for training monitoring
        with torch.no_grad():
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

    @staticmethod
    def build_network_architecture(plans_manager, dataset_json, configuration_manager,
                                   num_input_channels, enable_deep_supervision: bool = True):
        """Build V-Net architecture."""
        from .vnet_nnunet import VNetForNNUNet

        label_manager = plans_manager.get_label_manager(dataset_json)
        num_output_channels = label_manager.num_segmentation_heads

        print("=" * 60)
        print("BUILDING V-NET ARCHITECTURE")
        print("=" * 60)
        print(f"  Input channels:  {num_input_channels}")
        print(f"  Output classes:  {num_output_channels}")
        print("  Deep supervision: DISABLED")

        network = VNetForNNUNet(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=False,
            elu=True
        )
        network.apply(VNetForNNUNet.initialize)

        total_params = sum(p.numel() for p in network.parameters())
        trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
        print(f"  Total parameters:     {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print("=" * 60)
        return network

    def set_deep_supervision_enabled(self, enabled):
        """
        No-op override. V-Net doesn't have multi-scale outputs.

        The default nnUNetTrainer tries to set self.network.decoder.deep_supervision,
        which would fail. This override prevents that.
        """
        pass

    def _get_deep_supervision_scales(self):
        """V-Net does not use deep supervision."""
        return None

    def validation_step(self, batch: dict) -> dict:
        """Override to fix deep-supervision indexing bug for V-Net.

        Base nnUNetTrainer.validation_step does output=output[0] assuming
        deep supervision returns a list. V-Net returns a single tensor,
        so output[0] selects the first batch sample instead of the first
        scale — breaking all validation metrics.
        """
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        with torch.autocast(self.device.type, enabled=True, dtype=torch.bfloat16) if self.device.type == 'cuda' else dummy_context():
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

        from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}

    def _build_loss(self):
        """
        Build clDice + CE + Dice loss WITHOUT DeepSupervisionWrapper.

        Same loss as parent (nnUNetTrainerCLDicePseudoDice) but without the
        deep supervision wrapping since V-Net outputs only full-resolution.
        """
        if self.label_manager.has_regions:
            raise NotImplementedError("clDice loss not implemented for region-based training")

        # Load class weights from dataset.json if available
        ce_kwargs = {}
        class_weights = self.dataset_json.get('class_weights', None)

        if class_weights is not None:
            if not isinstance(class_weights, (list, tuple)) or len(class_weights) != 2:
                self.print_to_log_file(
                    f"WARNING: Invalid class_weights format in dataset.json "
                    f"(expected list of 2 values, got {class_weights})")
                self.print_to_log_file("Using unweighted CE loss")
            else:
                weight_tensor = torch.tensor(class_weights, device=self.device,
                                             dtype=torch.float32)
                ce_kwargs['weight'] = weight_tensor
                self.print_to_log_file(f"Using class weights for CE loss: {class_weights}")
                self.print_to_log_file(
                    f"  Background: {class_weights[0]:.4f}, Vessel: {class_weights[1]:.4f}")
        else:
            self.print_to_log_file(
                "No class weights found in dataset.json - using unweighted CE loss")

        # Create the combined loss (same as parent)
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

        self.print_to_log_file(f"V-Net loss built (NO deep supervision wrapper):")
        self.print_to_log_file(f"  CE={self.weight_ce}, Dice={self.weight_dice}, "
                               f"clDice={self.weight_cldice}")

        # NO DeepSupervisionWrapper - V-Net outputs only at full resolution
        return loss
