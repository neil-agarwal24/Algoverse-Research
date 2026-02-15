"""
V-Net for nnU-Net v2 - Adapted from Milletari et al. 2016

This is a modified version of V-Net (https://github.com/mattmacy/vnet.pytorch)
adapted for nnU-Net v2 compatibility.

Changes from original V-Net:
- Parameterized input_channels (not hardcoded to 1)
- Parameterized num_classes (not hardcoded to 2)
- Returns raw logits (NO softmax) of shape (B, num_classes, D, H, W)
- Accepts deep_supervision kwarg (ignored - V-Net doesn't support multi-scale)
- Uses InstanceNorm3d instead of BatchNorm3d (nnU-Net convention)
- Fixed InputTransition bug (original had torch.cat on wrong dimension)

Architecture:
    5 resolution levels with stride-2 downsampling/upsampling
    Residual connections within each stage
    Skip connections between encoder/decoder
    ELU or PReLU activations (configurable)

    Encoder:  16 -> 32 -> 64 -> 128 -> 256
    Decoder:  256 -> 256 -> 128 -> 64 -> 32 -> num_classes

Requires input divisible by 2^4 = 16 along all spatial dimensions.

Reference:
    Milletari et al. "V-Net: Fully Convolutional Neural Networks for
    Volumetric Medical Image Segmentation" 3DV 2016
"""

import torch
import torch.nn as nn


def passthrough(x, **kwargs):
    """Identity function (used as dropout placeholder)."""
    return x


def ELUCons(elu, nchan):
    """Choose activation: ELU (True) or PReLU (False)."""
    if elu:
        return nn.ELU(inplace=True)
    else:
        return nn.PReLU(nchan)


class LUConv(nn.Module):
    """
    Single (InstanceNorm -> Activation -> Conv5x5x5) block.
    """
    def __init__(self, nchan, elu):
        super(LUConv, self).__init__()
        self.norm1 = nn.InstanceNorm3d(nchan, affine=True)
        self.act1 = ELUCons(elu, nchan)
        self.conv1 = nn.Conv3d(nchan, nchan, kernel_size=5, padding=2)

    def forward(self, x):
        out = self.norm1(x)
        out = self.act1(out)
        out = self.conv1(out)
        return out


def _make_nConv(nchan, depth, elu):
    """Stack of LUConv blocks."""
    layers = []
    for _ in range(depth):
        layers.append(LUConv(nchan, elu))
    return nn.Sequential(*layers)


class InputTransition(nn.Module):
    """
    Initial block: projects input_channels -> 16 channels.

    FIXED from original: The original V-Net used torch.cat on the batch
    dimension instead of channel dimension for the residual connection.
    This version correctly tiles along the channel dimension.
    """
    def __init__(self, input_channels, outChans, elu):
        super(InputTransition, self).__init__()
        self.input_channels = input_channels
        self.outChans = outChans

        self.conv1 = nn.Conv3d(input_channels, outChans, kernel_size=5, padding=2)
        self.norm1 = nn.InstanceNorm3d(outChans, affine=True)
        self.act1 = ELUCons(elu, outChans)

    def forward(self, x):
        # Initial convolution: input_channels -> outChans
        out = self.conv1(x)
        out = self.norm1(out)

        # Residual: tile input along channel dim to match outChans
        reps = self.outChans // self.input_channels
        remainder = self.outChans % self.input_channels
        if reps > 0:
            x_repeat = x.repeat(1, reps, 1, 1, 1)
            if remainder > 0:
                x_repeat = torch.cat([x_repeat, x[:, :remainder]], dim=1)
        else:
            x_repeat = x[:, :self.outChans]

        out = out + x_repeat
        out = self.act1(out)
        return out


class DownTransition(nn.Module):
    """
    Encoder block: stride-2 downsampling + residual convolutions.

    inChans -> 2*inChans via strided conv, then nConvs residual blocks.
    """
    def __init__(self, inChans, nConvs, elu, dropout=False):
        super(DownTransition, self).__init__()
        outChans = 2 * inChans
        self.down_conv = nn.Conv3d(inChans, outChans, kernel_size=2, stride=2)
        self.norm1 = nn.InstanceNorm3d(outChans, affine=True)
        self.do1 = passthrough
        self.act1 = ELUCons(elu, outChans)
        self.act2 = ELUCons(elu, outChans)
        if dropout:
            self.do1 = nn.Dropout3d()
        self.ops = _make_nConv(outChans, nConvs, elu)

    def forward(self, x):
        down = self.down_conv(x)
        down = self.norm1(down)
        down = self.act1(down)
        out = self.do1(down)
        out = self.ops(out)
        out = out + down  # Residual connection
        out = self.act2(out)
        return out


class UpTransition(nn.Module):
    """
    Decoder block: stride-2 transposed conv upsampling + skip concatenation + residual convs.
    """
    def __init__(self, inChans, outChans, nConvs, elu, dropout=False):
        super(UpTransition, self).__init__()
        self.up_conv = nn.ConvTranspose3d(inChans, outChans // 2, kernel_size=2, stride=2)
        self.norm1 = nn.InstanceNorm3d(outChans // 2, affine=True)
        self.do1 = passthrough
        self.act1 = ELUCons(elu, outChans // 2)
        self.act2 = ELUCons(elu, outChans)
        if dropout:
            self.do1 = nn.Dropout3d()
        self.ops = _make_nConv(outChans, nConvs, elu)

    def forward(self, x, skipx):
        out = self.up_conv(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.do1(out)

        # Concatenate with skip connection from encoder
        xcat = torch.cat([out, skipx], dim=1)
        out = self.ops(xcat)

        # Residual connection (add to concatenated input)
        out = out + xcat
        out = self.act2(out)
        return out


class OutputTransition(nn.Module):
    """
    Final prediction block: projects to num_classes.

    CRITICAL: NO softmax applied. nnU-Net requires raw logits.
    """
    def __init__(self, inChans, num_classes, elu):
        super(OutputTransition, self).__init__()
        self.conv1 = nn.Conv3d(inChans, num_classes, kernel_size=5, padding=2)
        self.norm1 = nn.InstanceNorm3d(num_classes, affine=True)
        self.act1 = ELUCons(elu, num_classes)
        self.conv2 = nn.Conv3d(num_classes, num_classes, kernel_size=1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.conv2(out)
        # NO softmax - nnU-Net applies it separately during inference
        return out


class VNetForNNUNet(nn.Module):
    """
    V-Net adapted for nnU-Net v2.

    Args:
        input_channels: Number of input modalities (e.g., 2 for T1+T2)
        num_classes: Number of output classes (e.g., 2 for background+vessel)
        deep_supervision: Accepted but ignored (V-Net has no multi-scale outputs)
        elu: Use ELU (True) or PReLU (False) activations

    Input:
        x: (B, input_channels, D, H, W) where D, H, W are each divisible by 16

    Output:
        logits: (B, num_classes, D, H, W) - raw logits, NO softmax
    """
    def __init__(self, input_channels, num_classes, deep_supervision=False, elu=True):
        super(VNetForNNUNet, self).__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        if deep_supervision:
            print("Warning: V-Net does not support deep supervision. "
                  "Ignoring deep_supervision=True.")

        # ----- Encoder path -----
        self.in_tr = InputTransition(input_channels, 16, elu)    # input -> 16
        self.down_tr32 = DownTransition(16, 1, elu)              # 16 -> 32
        self.down_tr64 = DownTransition(32, 2, elu)              # 32 -> 64
        self.down_tr128 = DownTransition(64, 3, elu, dropout=True)   # 64 -> 128
        self.down_tr256 = DownTransition(128, 2, elu, dropout=True)  # 128 -> 256

        # ----- Decoder path -----
        self.up_tr256 = UpTransition(256, 256, 2, elu, dropout=True)  # 256+128 -> 256
        self.up_tr128 = UpTransition(256, 128, 2, elu, dropout=True)  # 256+64 -> 128
        self.up_tr64 = UpTransition(128, 64, 1, elu)                  # 128+32 -> 64
        self.up_tr32 = UpTransition(64, 32, 1, elu)                   # 64+16 -> 32

        # ----- Output -----
        self.out_tr = OutputTransition(32, num_classes, elu)

        # Dummy decoder object so nnU-Net's set_deep_supervision_enabled() doesn't crash
        # (it tries to access self.network.decoder.deep_supervision)
        self.decoder = nn.Module()
        self.decoder.deep_supervision = False

    def forward(self, x):
        # Encoder
        out16 = self.in_tr(x)        # -> (B, 16, D, H, W)
        out32 = self.down_tr32(out16)  # -> (B, 32, D/2, H/2, W/2)
        out64 = self.down_tr64(out32)  # -> (B, 64, D/4, H/4, W/4)
        out128 = self.down_tr128(out64)  # -> (B, 128, D/8, H/8, W/8)
        out256 = self.down_tr256(out128) # -> (B, 256, D/16, H/16, W/16)

        # Decoder with skip connections
        out = self.up_tr256(out256, out128)  # -> (B, 256, D/8, H/8, W/8)
        out = self.up_tr128(out, out64)      # -> (B, 128, D/4, H/4, W/4)
        out = self.up_tr64(out, out32)       # -> (B, 64, D/2, H/2, W/2)
        out = self.up_tr32(out, out16)       # -> (B, 32, D, H, W)

        # Final prediction (raw logits)
        out = self.out_tr(out)  # -> (B, num_classes, D, H, W)
        return out

    @staticmethod
    def initialize(module):
        """Kaiming initialization for conv/deconv layers."""
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.InstanceNorm3d):
            if module.weight is not None:
                nn.init.constant_(module.weight, 1)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
