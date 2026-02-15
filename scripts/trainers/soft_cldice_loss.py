"""
Soft clDice Loss Implementation for nnU-Net

clDice (centerline Dice) is designed for tubular structure segmentation.
It weights the loss based on skeleton/centerline voxels to preserve topology.

Reference:
- Shit et al. "clDice - A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation"
  CVPR 2021. https://arxiv.org/abs/2003.07311

The loss combines:
1. Soft Dice loss (standard volumetric overlap)
2. Soft clDice loss (skeleton-weighted overlap)

Formula:
    clDice = 2 * (|S_pred ∩ V_gt| + |S_gt ∩ V_pred|) / (|S_pred| + |S_gt|)
    
Where S = skeleton, V = volume
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """
    Soft morphological erosion using min-pooling.
    Works for both 2D and 3D tensors.
    """
    if len(img.shape) == 4:  # 2D: B, C, H, W
        p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
        p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
        return torch.min(p1, p2)
    elif len(img.shape) == 5:  # 3D: B, C, D, H, W
        p1 = -F.max_pool3d(-img, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0))
        p2 = -F.max_pool3d(-img, kernel_size=(1, 3, 1), stride=(1, 1, 1), padding=(0, 1, 0))
        p3 = -F.max_pool3d(-img, kernel_size=(1, 1, 3), stride=(1, 1, 1), padding=(0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)
    else:
        raise ValueError(f"Expected 4D or 5D tensor, got {len(img.shape)}D")


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """
    Soft morphological dilation using max-pooling.
    Works for both 2D and 3D tensors.
    """
    if len(img.shape) == 4:  # 2D
        return F.max_pool2d(img, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    elif len(img.shape) == 5:  # 3D
        return F.max_pool3d(img, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1))
    else:
        raise ValueError(f"Expected 4D or 5D tensor, got {len(img.shape)}D")


def soft_open(img: torch.Tensor) -> torch.Tensor:
    """Soft morphological opening (erosion followed by dilation)."""
    return soft_dilate(soft_erode(img))


def soft_skeleton(img: torch.Tensor, num_iter: int = 3) -> torch.Tensor:
    """
    Compute soft skeleton using iterative erosion and opening.
    
    The skeleton is computed as the union of (eroded - opened) at each iteration.
    More iterations = thinner skeleton but slower computation.
    
    Args:
        img: Input tensor (B, C, ...) with values in [0, 1]
        num_iter: Number of iterations for skeletonization
        
    Returns:
        Soft skeleton tensor with same shape as input
    """
    img_eroded = img.clone()
    skeleton = torch.zeros_like(img)
    
    for i in range(num_iter):
        img_eroded = soft_erode(img_eroded)
        img_opened = soft_open(img_eroded)
        skeleton = skeleton + F.relu(img_eroded - img_opened)
    
    return skeleton


class SoftclDiceLoss(nn.Module):
    """
    Soft clDice Loss for tubular structure segmentation.
    
    Computes topology-preserving loss by comparing skeletons.
    
    Args:
        apply_nonlin: Function to apply to network output (e.g., softmax, sigmoid)
        batch_dice: If True, compute dice over entire batch; if False, compute per-sample
        do_bg: If True, include background class in loss computation
        smooth: Smoothing factor to prevent division by zero
        num_iter: Number of iterations for skeleton computation (more = thinner skeleton)
    """
    
    def __init__(
        self,
        apply_nonlin: callable = None,
        batch_dice: bool = False,
        do_bg: bool = True,
        smooth: float = 1e-5,
        num_iter: int = 3
    ):
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.batch_dice = batch_dice
        self.do_bg = do_bg
        self.smooth = smooth
        self.num_iter = num_iter
    
    def forward(
        self,
        net_output: torch.Tensor,
        target: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute soft clDice loss.
        
        Args:
            net_output: Network output (B, C, ...) - logits
            target: Ground truth (B, 1, ...) or one-hot (B, C, ...)
            loss_mask: Optional mask to ignore certain voxels
            
        Returns:
            Scalar loss value
        """
        # Apply nonlinearity (softmax/sigmoid)
        if self.apply_nonlin is not None:
            net_output = self.apply_nonlin(net_output)
        
        # Handle target shape
        if target.shape[1] == 1:
            # Convert to one-hot
            num_classes = net_output.shape[1]
            target_onehot = torch.zeros_like(net_output)
            target_onehot.scatter_(1, target.long(), 1)
            target = target_onehot
        
        # Ensure target is float
        target = target.float()
        
        # Skip background if needed
        if not self.do_bg:
            net_output = net_output[:, 1:]
            target = target[:, 1:]
        
        # Apply loss mask if provided
        if loss_mask is not None:
            net_output = net_output * loss_mask
            target = target * loss_mask
        
        # Compute skeletons
        skel_pred = soft_skeleton(net_output, self.num_iter)
        skel_target = soft_skeleton(target, self.num_iter)
        
        # clDice: intersection of skeleton with opposite volume
        # Tprec = |S_pred ∩ V_gt| / |S_pred|
        # Tsens = |S_gt ∩ V_pred| / |S_gt|
        
        if self.batch_dice:
            axes = [0] + list(range(2, net_output.ndim))
        else:
            axes = list(range(2, net_output.ndim))
        
        # Precision: skeleton of prediction intersected with target volume
        tprec = ((skel_pred * target).sum(dim=axes) + self.smooth) / \
                (skel_pred.sum(dim=axes) + self.smooth)
        
        # Sensitivity: skeleton of target intersected with predicted volume  
        tsens = ((skel_target * net_output).sum(dim=axes) + self.smooth) / \
                (skel_target.sum(dim=axes) + self.smooth)
        
        # clDice = 2 * Tprec * Tsens / (Tprec + Tsens)
        # Simplified: harmonic mean
        cl_dice = 2.0 * tprec * tsens / (tprec + tsens + self.smooth)
        
        # Return 1 - clDice as loss
        cl_dice_loss = 1.0 - cl_dice.mean()
        
        return cl_dice_loss


class DC_and_clDice_loss(nn.Module):
    """
    Combined Dice + clDice + Cross-Entropy loss.
    
    This is the recommended loss for vessel segmentation as it:
    1. Optimizes volumetric overlap (Dice)
    2. Preserves topology (clDice)
    3. Handles class imbalance (weighted CE)
    
    Args:
        soft_dice_kwargs: Arguments for SoftDiceLoss
        cldice_kwargs: Arguments for SoftclDiceLoss
        ce_kwargs: Arguments for CrossEntropyLoss
        weight_ce: Weight for CE loss (default: 1.0)
        weight_dice: Weight for Dice loss (default: 1.0)
        weight_cldice: Weight for clDice loss (default: 0.5)
        ignore_label: Label to ignore in loss computation
    """
    
    def __init__(
        self,
        soft_dice_kwargs: dict,
        cldice_kwargs: dict,
        ce_kwargs: dict,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        weight_cldice: float = 0.5,
        ignore_label: Optional[int] = None,
        dice_class=None
    ):
        super().__init__()
        from nnunetv2.training.loss.dice import SoftDiceLoss
        from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
        from nnunetv2.utilities.helpers import softmax_helper_dim1
        
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label
        
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.weight_cldice = weight_cldice
        self.ignore_label = ignore_label
        
        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.dc = SoftDiceLoss(apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs)
        self.cldice = SoftclDiceLoss(apply_nonlin=softmax_helper_dim1, **cldice_kwargs)
    
    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            net_output: Network output logits (B, C, ...)
            target: Ground truth (B, 1, ...)
            
        Returns:
            Weighted sum of CE, Dice, and clDice losses
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'ignore label not implemented for one-hot targets'
            mask = target != self.ignore_label
            target_dice = torch.where(mask, target, 0)
            num_fg = mask.sum()
        else:
            target_dice = target
            mask = None
        
        # Compute individual losses
        dc_loss = self.dc(net_output, target_dice, loss_mask=mask) if self.weight_dice != 0 else 0
        cldice_loss = self.cldice(net_output, target_dice, loss_mask=mask) if self.weight_cldice != 0 else 0
        ce_loss = self.ce(net_output, target[:, 0]) if self.weight_ce != 0 and \
                  (self.ignore_label is None or num_fg > 0) else 0
        
        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_cldice * cldice_loss
        
        return result
