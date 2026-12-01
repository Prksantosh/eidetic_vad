"""MRSP-Loss for normal-only, next-frame predictive video anomaly detection.

Motion-Aware Robust Structural Prediction Loss (MRSP) =
    w_char * Charbonnier(prediction, next_frame)
  + w_ms_ssim * (1 - MS_SSIM(prediction, next_frame))
  + w_motion_grad * MotionAwareGradient(prediction, next_frame, last_input_frame)

All image tensors are float [B, C, H, W] in [0, 1]. This implementation is
self-contained, differentiable, and works on CPU and CUDA without extra packages.

MS-SSIM follows the usual multiscale construction with Gaussian local statistics.
For small images, it automatically uses fewer scales and renormalizes their
weights. This approximation is documented here because using fewer scales is
not identical to full, five-scale MS-SSIM.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MultiScaleSSIM(nn.Module):
    """Differentiable multiscale SSIM, returning one batch-averaged score.

    Args:
        data_range: Intensity range of inputs, normally 1.0 for sigmoid output.
        window_size: Odd Gaussian filter width. May shrink for tiny images.
        sigma: Standard deviation of Gaussian window in pixels.
        scale_weights: Weights for progressive pyramid levels. Standard five-scale
            settings; if the input supports fewer scales, prefix weights are
            renormalized, producing an explicitly approximate low-resolution mode.
        eps: Numerical epsilon for stabilizing fractional powers.
    """

    def __init__(
        self,
        data_range: float = 1.0,
        window_size: int = 11,
        sigma: float = 1.5,
        scale_weights: Tuple[float, ...] = (
            0.0448, 0.2856, 0.3001, 0.2363, 0.1333
        ),
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if data_range <= 0:
            raise ValueError("data_range must be positive")
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError("window_size must be odd and >= 3")
        if sigma <= 0 or eps <= 0:
            raise ValueError("sigma and eps must be positive")
        if not scale_weights or any(w <= 0 for w in scale_weights):
            raise ValueError("scale_weights must be nonempty and strictly positive")
        self.data_range = float(data_range)
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        self.eps = float(eps)
        self.register_buffer(
            "scale_weights",
            torch.tensor(scale_weights, dtype=torch.float32),
            persistent=False,
        )

    def _gaussian_kernel(self, width: int, reference: Tensor) -> Tensor:
        # Separate horizontal/vertical 1D Gaussian filters for lower FLOPs.
        coords = torch.arange(width, dtype=reference.dtype, device=reference.device)
        coords -= (width - 1) / 2.0
        values = torch.exp(-(coords.square()) / (2.0 * self.sigma**2))
        return values / values.sum()

    @staticmethod
    def _filter(x: Tensor, g: Tensor) -> Tensor:
        channels = x.shape[1]
        half = g.numel() // 2
        # Reflection padding keeps SSIM maps spatially aligned at all scales.
        # Each level is guaranteed to be at least as large as the kernel.
        kernel_x = g.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        kernel_y = g.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        x = F.conv2d(F.pad(x, (half, half, 0, 0), mode="reflect"), kernel_x, groups=channels)
        x = F.conv2d(F.pad(x, (0, 0, half, half), mode="reflect"), kernel_y, groups=channels)
        return x

    def _ssim_and_cs(self, pred: Tensor, target: Tensor, kernel: Tensor) -> Tuple[Tensor, Tensor]:
        # One shared filter pass for all five moment tensors is cheaper than
        # separate convolutions for x, y, x², y² and xy.
        channels = pred.shape[1]
        combined = torch.cat(
            (pred, target, pred.square(), target.square(), pred * target), dim=1
        )
        mu_x, mu_y, e_x2, e_y2, e_xy = self._filter(combined, kernel).split(channels, dim=1)

        sigma_x2 = (e_x2 - mu_x.square()).clamp_min(0)
        sigma_y2 = (e_y2 - mu_y.square()).clamp_min(0)
        sigma_xy = e_xy - mu_x * mu_y

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        luminance = (2 * mu_x * mu_y + c1) / (mu_x.square() + mu_y.square() + c1)
        contrast_structure = (2 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2)
        # Average over channel and spatial dimensions, retaining batch axis.
        ssim = (luminance * contrast_structure).mean(dim=(1, 2, 3))
        cs = contrast_structure.mean(dim=(1, 2, 3))
        return ssim, cs

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape or pred.ndim != 4:
            raise ValueError("MS-SSIM expects matching [B, C, H, W] images")
        if min(pred.shape[-2:]) < 3:
            raise ValueError("Image height and width must both be >= 3")

        # Float32 for stable local variances, even with AMP/half predictions.
        x, y = pred.float(), target.float()
        min_spatial = min(x.shape[-2:])
        kernel_width = min(self.window_size, min_spatial)
        if kernel_width % 2 == 0:
            kernel_width -= 1

        # Number of scales supported with the same Gaussian kernel width.
        max_levels = min(len(self.scale_weights), 1 + int((min_spatial // kernel_width).bit_length() - 1))
        # Floor pooling can shrink odd-sized maps more rapidly than the formula
        # above predicts. Verify actual spatial sizes before adding scales.
        shapes = []
        hh, ww = x.shape[-2:]
        for _ in range(max_levels):
            if min(hh, ww) < kernel_width:
                break
            shapes.append((hh, ww))
            hh, ww = hh // 2, ww // 2
        levels = len(shapes)
        if levels == 0:
            raise RuntimeError("No valid MS-SSIM pyramid levels")

        weights = self.scale_weights[:levels].to(device=x.device, dtype=x.dtype)
        weights = weights / weights.sum()
        kernel = self._gaussian_kernel(kernel_width, x)
        factors = []
        for level in range(levels):
            score, cs = self._ssim_and_cs(x, y, kernel)
            # MS-SSIM uses cs at all but the coarsest level and full SSIM last.
            quantity = score if level == levels - 1 else cs
            factors.append(quantity.clamp_min(self.eps) ** weights[level])
            if level < levels - 1:
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
                y = F.avg_pool2d(y, kernel_size=2, stride=2)

        product = torch.stack(factors).prod(dim=0)  # [B]
        return product.mean()


class MotionAwareGradientLoss(nn.Module):
    """Motion-weighted horizontal and vertical finite-difference loss.

    The motion proxy is the mean RGB absolute difference between the observed
    last input frame and the next-frame target. The target and proxy are used
    ONLY for training: they are not needed to generate VAD anomaly scores.
    Gradients use averaged weights of the two endpoint pixels of each edge.
    """

    def __init__(self, beta: float = 1.0, max_relative_motion: float = 2.0, eps: float = 1e-6):
        super().__init__()
        if beta < 0 or max_relative_motion <= 0 or eps <= 0:
            raise ValueError("beta >= 0, max_relative_motion > 0, eps > 0 required")
        self.beta = float(beta)
        self.max_relative_motion = float(max_relative_motion)
        self.eps = float(eps)

    def forward(self, pred: Tensor, target: Tensor, previous_frame: Tensor) -> Tensor:
        if pred.shape != target.shape or previous_frame.shape != target.shape:
            raise ValueError("pred, target, and previous_frame must all have identical shapes")
        if pred.ndim != 4 or min(pred.shape[-2:]) < 2:
            raise ValueError("Expected [B, C, H, W], H and W >= 2")

        # Stop gradients through the mask; target and previous are observations.
        with torch.no_grad():
            motion = (target.float() - previous_frame.float()).abs().mean(dim=1, keepdim=True)
            normalizer = motion.mean(dim=(2, 3), keepdim=True).clamp_min(self.eps)
            relative_motion = (motion / normalizer).clamp(0.0, self.max_relative_motion)
            weights = 1.0 + self.beta * relative_motion  # [B,1,H,W]

        x = pred.float()
        y = target.float()
        # Directionally aligned edge errors, averaged across color channels.
        error_x = ((x[:, :, :, 1:] - x[:, :, :, :-1]) -
                   (y[:, :, :, 1:] - y[:, :, :, :-1])).abs().mean(dim=1, keepdim=True)
        error_y = ((x[:, :, 1:, :] - x[:, :, :-1, :]) -
                   (y[:, :, 1:, :] - y[:, :, :-1, :])).abs().mean(dim=1, keepdim=True)
        wx = 0.5 * (weights[:, :, :, 1:] + weights[:, :, :, :-1])
        wy = 0.5 * (weights[:, :, 1:, :] + weights[:, :, :-1, :])
        loss_x = (error_x * wx).sum(dim=(1, 2, 3)) / wx.sum(dim=(1, 2, 3)).clamp_min(self.eps)
        loss_y = (error_y * wy).sum(dim=(1, 2, 3)) / wy.sum(dim=(1, 2, 3)).clamp_min(self.eps)
        return (0.5 * (loss_x + loss_y)).mean()


class MRSPLoss(nn.Module):
    """Motion-aware Robust Structural Prediction Loss.

    Default weights (0.60, 0.25, 0.15) are starting values, NOT tuned or
    validated coefficients. Expose each term for independent loss ablations.

    Usage:
        criterion = MRSPLoss()
        loss, stats = criterion(y_hat, y_next, x_last, return_components=True)
        loss.backward()

    Args:
        lambda_char: Charbonnier coefficient.
        lambda_ms_ssim: MS-SSIM loss coefficient.
        lambda_motion_grad: Motion-aware gradient coefficient.
        charbonnier_eps: Smoothing constant for Charbonnier.
        motion_beta: Motion emphasis factor, 0 means unweighted gradients.
        max_relative_motion: Upper clip on mean-normalized motion map.
        data_range: Input intensity scale, 1.0 for [0, 1].
        ms_ssim_window_size: Gaussian window width.
        ms_ssim_sigma: Gaussian window standard deviation.
    """

    def __init__(
        self,
        lambda_char: float = 0.60,
        lambda_ms_ssim: float = 0.25,
        lambda_motion_grad: float = 0.15,
        charbonnier_eps: float = 1e-3,
        motion_beta: float = 1.0,
        max_relative_motion: float = 2.0,
        data_range: float = 1.0,
        ms_ssim_window_size: int = 11,
        ms_ssim_sigma: float = 1.5,
    ) -> None:
        super().__init__()
        coefs = (lambda_char, lambda_ms_ssim, lambda_motion_grad)
        if any(v < 0 for v in coefs) or sum(coefs) == 0:
            raise ValueError("Loss coefficients must be nonnegative and at least one positive")
        if charbonnier_eps <= 0:
            raise ValueError("charbonnier_eps must be positive")
        self.lambda_char = float(lambda_char)
        self.lambda_ms_ssim = float(lambda_ms_ssim)
        self.lambda_motion_grad = float(lambda_motion_grad)
        self.charbonnier_eps = float(charbonnier_eps)
        self.ms_ssim = MultiScaleSSIM(
            data_range=data_range,
            window_size=ms_ssim_window_size,
            sigma=ms_ssim_sigma,
        )
        self.motion_gradient = MotionAwareGradientLoss(
            beta=motion_beta,
            max_relative_motion=max_relative_motion,
        )

    def forward(
        self,
        predicted: Tensor,
        target: Tensor,
        previous_frame: Tensor,
        return_components: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]:
        """Compute loss for one predicted frame at t+1 given observed frame t.

        All arguments have shape [B,C,H,W]. Inputs should be consistently
        normalized to [0,1]; no ground-truth anomalies are used.
        """
        if not isinstance(predicted, Tensor) or not isinstance(target, Tensor) or not isinstance(previous_frame, Tensor):
            raise TypeError("predicted, target, and previous_frame must be tensors")
        if predicted.ndim != 4 or predicted.shape != target.shape or target.shape != previous_frame.shape:
            raise ValueError("Expected three matching tensors shaped [B, C, H, W]")
        if min(predicted.shape[-2:]) < 3:
            raise ValueError("MRSP-Loss requires height and width >= 3")
        if not (predicted.is_floating_point() and target.is_floating_point() and previous_frame.is_floating_point()):
            raise TypeError("All image tensors must have floating-point dtype")
        if predicted.device != target.device or predicted.device != previous_frame.device:
            raise ValueError("All image tensors must be on the same device")

        p, y = predicted.float(), target.float()
        zero = p.new_zeros(())

        charbonnier = zero
        if self.lambda_char:
            diff = p - y
            eps = self.charbonnier_eps
            charbonnier = (torch.sqrt(diff.square() + eps * eps) - eps).mean()

        ms_ssim_loss = zero
        if self.lambda_ms_ssim:
            ms_ssim_loss = 1.0 - self.ms_ssim(p, y)

        motion_grad = zero
        if self.lambda_motion_grad:
            motion_grad = self.motion_gradient(p, y, previous_frame)

        total = (
            self.lambda_char * charbonnier
            + self.lambda_ms_ssim * ms_ssim_loss
            + self.lambda_motion_grad * motion_grad
        )
        if return_components:
            # Return tensors; detach only when logging to avoid retaining graphs.
            return total, {
                "total": total,
                "charbonnier": charbonnier,
                "ms_ssim": ms_ssim_loss,
                "motion_gradient": motion_grad,
                "weighted_charbonnier": self.lambda_char * charbonnier,
                "weighted_ms_ssim": self.lambda_ms_ssim * ms_ssim_loss,
                "weighted_motion_gradient": self.lambda_motion_grad * motion_grad,
            }
        return total


if __name__ == "__main__":
    torch.manual_seed(42)
    criterion = MRSPLoss()
    pred = torch.sigmoid(torch.randn(2, 3, 64, 64, requires_grad=True))
    target = torch.rand(2, 3, 64, 64)
    last = torch.rand(2, 3, 64, 64)
    loss, terms = criterion(pred, target, last, return_components=True)
    loss.backward()
    print("MRSP-Loss self-check:")
    print({key: round(value.item(), 6) for key, value in terms.items()})
    print("Finite gradients:", torch.isfinite(pred.grad).all().item() if pred.is_leaf else "computed on non-leaf pred")
