"""RHCNet decoder WITHOUT squeeze-and-excitation for future-frame prediction.

This decoder uses the RHCBlock from rhc_encoder.py with use_se=False.
It is designed to decode one predicted bottleneck feature map, not a full
past-frame sequence, so it can later be connected to a temporal predictor.

No encoder shortcuts are used by default, to avoid trivial copying of past
frames that could suppress anomaly prediction errors.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from rhc_encoder import RHCBlock


class RHCDecoder(nn.Module):
    """SE-free four-stage RHC decoder.

    Input:  [B, bottleneck_channels, h, w]
    Output: [B, out_channels, 16*h, 16*w] (or requested output_size)

    For example: [B,192,16,16] -> [B,3,256,256].
    Upsampling is bilinear, followed by deformation-aware RHC residual blocks.
    The final projection is a 3x3 convolution without SE.
    """

    def __init__(
        self,
        bottleneck_channels: int = 192,
        stage_channels: Sequence[int] = (128, 64, 32, 32),
        kernel_sizes: Sequence[int] = (3, 3, 5, 7),
        deformable_stages: Sequence[bool] = (True, True, True, True),
        *,
        out_channels: int = 3,
        norm: str = "group",
        output_activation: str = "sigmoid",
        upsample_factor: int = 16,
    ) -> None:
        super().__init__()
        if len(stage_channels) != 4 or len(kernel_sizes) != 4 or len(deformable_stages) != 4:
            raise ValueError("stage_channels, kernel_sizes and deformable_stages require 4 entries")
        if output_activation not in ("sigmoid", "tanh", "none"):
            raise ValueError("output_activation must be 'sigmoid', 'tanh', or 'none'")
        if bottleneck_channels < 1 or out_channels < 1:
            raise ValueError("channel counts must be positive")
        self.bottleneck_channels = int(bottleneck_channels)
        self.out_channels = int(out_channels)
        if upsample_factor not in (8, 16):
            raise ValueError("upsample_factor must be 8 or 16")
        self.upsample_factor = int(upsample_factor)
        self.output_activation = output_activation
        self.stage_channels = tuple(int(v) for v in stage_channels)

        layers = []
        previous = bottleneck_channels
        for c, k, deform in zip(self.stage_channels, kernel_sizes, deformable_stages):
            layers.append(RHCBlock(
                previous,
                c,
                kernel_size=k,
                use_se=False,
                use_deformable=deform,
                norm=norm,
            ))
            previous = c
        self.stages = nn.ModuleList(layers)
        self.to_rgb = nn.Conv2d(previous, out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: Tensor,
        *,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Tensor:
        if x.ndim != 4:
            raise ValueError("decoder expects [B, C, H, W] (one predicted feature map)")
        if x.shape[1] != self.bottleneck_channels:
            raise ValueError(
                f"expected {self.bottleneck_channels} bottleneck channels; got {x.shape[1]}"
            )

        for i, block in enumerate(self.stages):
            # 16x16 input: upsample at every stage, 16x total.
            # 32x32 input: the first block keeps 32x32, then 3 upsamplings, 8x total.
            if self.upsample_factor == 16 or i > 0:
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(x)
        if output_size is not None:
            if len(output_size) != 2 or min(output_size) <= 0:
                raise ValueError("output_size must be a (height, width) pair of positive integers")
            if tuple(x.shape[-2:]) != tuple(output_size):
                x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        x = self.to_rgb(x)
        if self.output_activation == "sigmoid":
            return torch.sigmoid(x)  # images normalized to [0, 1]
        if self.output_activation == "tanh":
            return torch.tanh(x)     # images normalized to [-1, 1]
        return x                     # raw predictions / logits


RHC_Net_Decoder = RHCDecoder


if __name__ == "__main__":
    model = RHCDecoder().eval()
    with torch.no_grad():
        bottleneck = torch.randn(1, 192, 4, 4)
        predicted_frame = model(bottleneck)
    assert predicted_frame.shape == (1, 3, 64, 64)
    assert all(not hasattr(m, "se") or isinstance(m.se, nn.Identity)
               for m in model.modules())
    print("Predicted frame:", tuple(predicted_frame.shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
