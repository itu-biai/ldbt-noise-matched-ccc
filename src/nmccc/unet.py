"""2D U-Net denoiser and the SoftGLCM texture loss."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SoftGLCMLoss(nn.Module):
    """Mean absolute difference between soft gray-level co-occurrence matrices of prediction and target.

    Pixels are assigned softly to `levels` gray levels in [0, 1]. The matrices of four one-pixel offsets are
    symmetrized and normalized, compared one by one, and the four differences are averaged.
    """

    def __init__(
        self, levels: int = 32, offsets: Sequence[tuple[int, int]] = ((0, 1), (1, 0), (1, 1), (1, -1)), eps: float = 1e-8
    ) -> None:
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, 1.0, levels).view(1, levels, 1, 1))
        self.temperature, self.offsets, self.eps = 1.0 / levels, tuple(offsets), eps

    def _membership(self, image: torch.Tensor) -> torch.Tensor:
        return torch.softmax(-((image.float() - self.centers) ** 2) / (2.0 * self.temperature**2), dim=1)

    def _glcm(self, m: torch.Tensor, offset: tuple[int, int]) -> torch.Tensor:
        dy, dx = offset
        height, width = m.shape[-2:]
        first = m[:, :, max(0, -dy) : height - max(0, dy), max(0, -dx) : width - max(0, dx)]
        second = m[:, :, max(0, dy) : height + min(0, dy), max(0, dx) : width + min(0, dx)]
        glcm = torch.bmm(first.flatten(2), second.flatten(2).transpose(1, 2))
        glcm = glcm + glcm.transpose(1, 2)
        return glcm / (glcm.sum(dim=(1, 2), keepdim=True) + self.eps)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Loss of a batch of images (batch, 1, row, column)."""
        if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 1:
            raise ValueError("expected prediction and target of shape (batch, 1, rows, columns)")
        p, t = self._membership(prediction), self._membership(target)
        return torch.stack([(self._glcm(p, o) - self._glcm(t, o)).abs().mean() for o in self.offsets]).mean()


class DoubleConv(nn.Module):
    """Two 3 x 3 convolutions, each with batch normalization and ReLU."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return self.block(x)


class DownBlock(nn.Module):
    """Max pooling followed by a double convolution."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(kernel_size=2), DoubleConv(inputs, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return self.block(x)


class UpBlock(nn.Module):
    """Transposed convolution, concatenation with the skip input and a double convolution."""

    def __init__(self, inputs: int, skip: int, outputs: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(inputs, outputs, kernel_size=2, stride=2)
        self.conv = DoubleConv(outputs + skip, outputs)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample `x` and merge it with `skip`."""
        return self.conv(torch.cat([skip, self.up(x)], dim=1))


class UNet(nn.Module):
    """Four-level U-Net with a linear output. Input sides must be multiples of 16."""

    def __init__(self, base_features: int = 16) -> None:
        super().__init__()
        f = base_features
        self.input_block = DoubleConv(1, f)
        self.down1, self.down2 = DownBlock(f, 2 * f), DownBlock(2 * f, 4 * f)
        self.down3, self.down4 = DownBlock(4 * f, 8 * f), DownBlock(8 * f, 16 * f)
        self.up1, self.up2 = UpBlock(16 * f, 8 * f, 8 * f), UpBlock(8 * f, 4 * f, 4 * f)
        self.up3, self.up4 = UpBlock(4 * f, 2 * f, 2 * f), UpBlock(2 * f, f, f)
        self.output_layer = nn.Conv2d(f, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a batch of images (batch, 1, row, column)."""
        s1 = self.input_block(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        x = self.up1(self.down4(s4), s4)
        return self.output_layer(self.up4(self.up3(self.up2(x, s3), s2), s1))


def predict_slices(model: nn.Module, slices: np.ndarray, upper: float) -> np.ndarray:
    """Denoise (slice, row, column) in mm^-1. Input is clipped to [0, upper] and scaled to [0, 1]; output is scaled back."""
    device = next(model.parameters()).device
    out = np.empty_like(slices, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for z, image in enumerate(slices):
            x = torch.from_numpy(np.clip(image / upper, 0, 1).astype(np.float32))[None, None].to(device)
            rows, columns = x.shape[-2:]
            x = F.pad(x, (0, -columns % 16, 0, -rows % 16), mode="reflect")
            out[z] = model(x)[0, 0, :rows, :columns].float().cpu().numpy() * upper
    return out
