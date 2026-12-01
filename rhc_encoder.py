"""RHCNet-SE frame encoder for future-frame prediction / video anomaly detection.

Adapted from the uploaded RCH_NetSE.ipynb:
  * Retains the parallel convolution concept and SE channel attention.
  * Fixes the unused second convolution branch: both paths now contribute.
  * Implements genuine deformable sampling in the second path (optional).
  * Adds a learnable residual projection and a post-fusion 1x1 convolution.
  * Replaces intermediate sigmoid with SiLU; no classification/global-pool head.
  * Extracts features frame-by-frame without mixing time, returning [B,C,T,h,w].

The output layout is compatible with later integration at a 3D temporal
bottleneck; no temporal predictor is implemented in this module.
"""
from __future__ import annotations

from math import gcd
from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

try:
    from torchvision.ops import DeformConv2d
except (ImportError, RuntimeError) as exc:
    DeformConv2d = None
    _DEFORM_IMPORT_ERROR = exc
else:
    _DEFORM_IMPORT_ERROR = None


def _norm2d(channels: int, kind: str = "group") -> nn.Module:
    if kind == "group":
        return nn.GroupNorm(num_groups=gcd(channels, 8), num_channels=channels)
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError("norm must be 'group', 'batch' or 'none'")


class SEBlock(nn.Module):
    """Frame-wise squeeze-and-excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels and reduction must be positive")
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.fc(self.pool(x))


class RHCBlock(nn.Module):
    """Residual hybrid-convolution block, optionally with SE.

    x -> regular conv ---------+
      -> deformable conv ------+-> addition -> 1x1 fusion -> [SE] -> + shortcut -> SiLU

    When ``use_deformable=False``, the second path is a regular convolution,
    enabling a directly comparable non-deformable ablation. It never silently
    changes from deformable to regular when torchvision is unavailable.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        *,
        use_se: bool = True,
        use_deformable: bool = True,
        se_reduction: int = 16,
        norm: str = "group",
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels) < 1:
            raise ValueError("input and output channels must be positive")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd integer")
        pad = kernel_size // 2
        self.use_deformable = bool(use_deformable)
        self.use_se = bool(use_se)

        self.regular = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=pad, bias=False),
            _norm2d(out_channels, norm),
        )

        if self.use_deformable:
            if DeformConv2d is None:
                raise ImportError(
                    "DeformConv2d is required for the deformable branch. "
                    "Install a torchvision build compatible with your PyTorch "
                    "version, or set use_deformable=False for the ablation."
                ) from _DEFORM_IMPORT_ERROR
            self.offset = nn.Conv2d(
                in_channels, 2 * kernel_size * kernel_size,
                kernel_size=3, stride=1, padding=1, bias=True,
            )
            self.deformable = DeformConv2d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=1, padding=pad,
                bias=False,
            )
            # Starts with zero offsets (ordinary sampling) and learns offsets.
            nn.init.zeros_(self.offset.weight)
            nn.init.zeros_(self.offset.bias)
        else:
            self.offset = None
            self.deformable = nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size,
                padding=pad, bias=False,
            )
        self.deform_norm = _norm2d(out_channels, norm)

        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            _norm2d(out_channels, norm),
        )
        self.se = SEBlock(out_channels, se_reduction) if use_se else nn.Identity()
        self.shortcut = (
            nn.Identity() if in_channels == out_channels else
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                _norm2d(out_channels, norm),
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        a = self.regular(x)
        if self.use_deformable:
            offsets = self.offset(x)
            b = self.deformable(x, offsets)
        else:
            b = self.deformable(x)
        b = self.deform_norm(b)
        merged = self.fuse(a + b)
        merged = self.se(merged)
        return self.act(merged + self.shortcut(x))


class RHCEncoderSE(nn.Module):
    """SE-enhanced, deformable RHC frame encoder.

    Input:
        [B, T, 3, H, W] (default), or [B, 3, T, H, W] if
        ``input_layout='BCTHW'``, or [N, 3, H, W] for independent frames.
    Output:
        [B, C_out, T, H/16, W/16] for 5D inputs; [N, C_out, H/16, W/16]
        for 4D inputs.

    All four stages are evaluated independently per input frame. The encoder
    does not use future frames, pool away the time axis, or form a classifier.
    ``return_skips=True`` returns a tuple of four pre-pooling features in the
    same layout as the output; skip fusion is intentionally not implemented.
    """

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Sequence[int] = (32, 64, 128, 192),
        kernel_sizes: Sequence[int] = (7, 5, 3, 3),
        deformable_stages: Sequence[bool] = (True, True, True, True),
        *,
        se_reduction: int = 16,
        norm: str = "group",
        input_layout: str = "BTCHW",
        output_stride: int = 16,
    ) -> None:
        super().__init__()
        if len(stage_channels) != 4 or len(kernel_sizes) != 4 or len(deformable_stages) != 4:
            raise ValueError("stage_channels, kernel_sizes and deformable_stages require 4 entries")
        if input_layout not in ("BTCHW", "BCTHW"):
            raise ValueError("input_layout must be 'BTCHW' or 'BCTHW'")
        self.in_channels = int(in_channels)
        self.stage_channels = tuple(int(v) for v in stage_channels)
        self.out_channels = self.stage_channels[-1]
        if output_stride not in (8, 16):
            raise ValueError("output_stride must be 8 or 16")
        self.output_stride = int(output_stride)
        self.input_layout = input_layout

        blocks = []
        previous = self.in_channels
        for c, k, deform in zip(self.stage_channels, kernel_sizes, deformable_stages):
            blocks.append(RHCBlock(
                previous, c, k,
                use_se=True,
                use_deformable=deform,
                se_reduction=se_reduction,
                norm=norm,
            ))
            previous = c
        self.stages = nn.ModuleList(blocks)
        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(
        self,
        x: Tensor,
        *,
        return_skips: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tuple[Tensor, ...]]]:
        if x.ndim == 5:
            if self.input_layout == "BCTHW":
                b, c, t, h, w = x.shape
                x = x.permute(0, 2, 1, 3, 4).contiguous()
            else:
                b, t, c, h, w = x.shape
            if c != self.in_channels:
                raise ValueError(f"expected {self.in_channels} channels; got {c}")
            x = x.reshape(b * t, c, h, w)
            sequence_input = True
        elif x.ndim == 4:
            n, c, h, w = x.shape
            if c != self.in_channels:
                raise ValueError(f"expected {self.in_channels} channels; got {c}")
            sequence_input = False
        else:
            raise ValueError("expected a 4D frame batch or 5D clip tensor")
        if h % self.output_stride or w % self.output_stride:
            raise ValueError(f"height and width must be multiples of {self.output_stride}")

        skips = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if return_skips:
                skips.append(x)
            # 16x16 bottleneck: downsample after all four blocks.
            # 32x32 bottleneck: keep the fourth block at 32x32.
            if self.output_stride == 16 or i < len(self.stages) - 1:
                x = self.downsample(x)

        if sequence_input:
            x = x.reshape(b, t, self.out_channels, h // self.output_stride, w // self.output_stride)
            x = x.permute(0, 2, 1, 3, 4).contiguous()
            if return_skips:
                feature_skips = []
                for feature, c_stage in zip(skips, self.stage_channels):
                    hs, ws = feature.shape[-2:]
                    feature = feature.reshape(b, t, c_stage, hs, ws)
                    feature_skips.append(feature.permute(0, 2, 1, 3, 4).contiguous())
                return x, tuple(feature_skips)
        elif return_skips:
            return x, tuple(skips)
        return x


# Alias for the user's original spelling.
RCH_NetSE_Encoder = RHCEncoderSE


if __name__ == "__main__":
    torch.manual_seed(0)
    model = RHCEncoderSE().eval()
    with torch.no_grad():
        sample = torch.randn(1, 2, 3, 64, 64)
        encoded, skips = model(sample, return_skips=True)
    assert encoded.shape == (1, 192, 2, 4, 4)
    assert [s.shape[1] for s in skips] == [32, 64, 128, 192]
    print("Encoded:", tuple(encoded.shape))
    print("Skip shapes:", [tuple(s.shape) for s in skips])
    print("Parameters:", sum(p.numel() for p in model.parameters()))
