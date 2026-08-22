from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.layers(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            SqueezeExcitation(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(x) + self.skip(x))


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = ResidualBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class PinnaHeatmapNet(nn.Module):
    """Residual coordinate-aware U-Net with full-resolution landmark heatmaps."""

    def __init__(
        self,
        in_channels: int = 2,
        n_landmarks: int = 85,
        width: int = 32,
    ) -> None:
        super().__init__()
        channels = [width, width * 2, width * 4, width * 8, width * 12]
        self.in_channels = in_channels
        self.n_landmarks = n_landmarks
        self.width = width

        self.stem = ResidualBlock(in_channels + 2, channels[0])
        self.down1 = DownBlock(channels[0], channels[1])
        self.down2 = DownBlock(channels[1], channels[2])
        self.down3 = DownBlock(channels[2], channels[3])
        self.down4 = DownBlock(channels[3], channels[4])
        self.bottleneck = nn.Sequential(
            ResidualBlock(channels[4], channels[4]),
            nn.Dropout2d(0.10),
            ResidualBlock(channels[4], channels[4]),
        )
        self.up3 = UpBlock(channels[4], channels[3], channels[3])
        self.up2 = UpBlock(channels[3], channels[2], channels[2])
        self.up1 = UpBlock(channels[2], channels[1], channels[1])
        self.up0 = UpBlock(channels[1], channels[0], channels[0])
        self.aux_quarter = nn.Conv2d(channels[2], n_landmarks, 1)
        self.head = nn.Sequential(
            ResidualBlock(channels[0], channels[0]),
            nn.Conv2d(channels[0], n_landmarks, 1),
        )
        self._initialize_heatmap_heads()

    def _initialize_heatmap_heads(self) -> None:
        for head in (self.aux_quarter, self.head[-1]):
            nn.init.normal_(head.weight, std=0.001)
            nn.init.constant_(head.bias, -2.19)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        coordinates = _coordinate_channels(
            image.shape[0],
            image.shape[-2],
            image.shape[-1],
            image.device,
            image.dtype,
        )
        e0 = self.stem(torch.cat([image, coordinates], dim=1))
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        e4 = self.bottleneck(self.down4(e3))
        d3 = self.up3(e4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        d0 = self.up0(d1, e0)
        return {
            "main": self.head(d0),
            "aux_quarter": self.aux_quarter(d2),
        }

    def config(self) -> dict:
        return {
            "in_channels": self.in_channels,
            "n_landmarks": self.n_landmarks,
            "width": self.width,
        }


def _coordinate_channels(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    coordinates = torch.stack([xx, yy], dim=0)
    return coordinates.unsqueeze(0).expand(batch_size, -1, -1, -1)
