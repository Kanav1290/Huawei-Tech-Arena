from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_heatmaps(
    landmark_pixels: torch.Tensor,
    image_size: tuple[int, int],
    sigma: float,
) -> torch.Tensor:
    height, width = image_size
    y = torch.arange(height, device=landmark_pixels.device, dtype=torch.float32)
    x = torch.arange(width, device=landmark_pixels.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    dx = xx.view(1, 1, height, width) - landmark_pixels[..., 0, None, None]
    dy = yy.view(1, 1, height, width) - landmark_pixels[..., 1, None, None]
    heatmaps = torch.exp(-(dx.square() + dy.square()) / (2.0 * sigma * sigma))
    peak = heatmaps.flatten(2).amax(dim=-1, keepdim=True).clamp_min(1e-8)
    return heatmaps / peak[..., None]


def focal_heatmap_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    prediction = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    positive = targets.eq(1.0)
    negative = ~positive
    negative_weight = (1.0 - targets).pow(4)
    positive_loss = torch.log(prediction) * (1.0 - prediction).pow(2) * positive
    negative_loss = (
        torch.log(1.0 - prediction)
        * prediction.pow(2)
        * negative_weight
        * negative
    )
    positive_count = positive.sum().clamp_min(1)
    return -(positive_loss.sum() + negative_loss.sum()) / positive_count


def soft_argmax_2d(
    logits: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    batch, landmarks, height, width = logits.shape
    probability = F.softmax(logits.float().flatten(2) / temperature, dim=-1)
    x = torch.linspace(0.0, 1.0, width, device=logits.device)
    y = torch.linspace(0.0, 1.0, height, device=logits.device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    coordinates = torch.stack([xx.flatten(), yy.flatten()], dim=-1)
    return torch.matmul(probability, coordinates).view(batch, landmarks, 2)


@torch.no_grad()
def decode_heatmaps(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, landmarks, height, width = logits.shape
    flat = logits.flatten(2)
    peak_value, peak_index = flat.max(dim=-1)
    y = torch.div(peak_index, width, rounding_mode="floor")
    x = peak_index % width

    left = _gather(logits, x - 1, y)
    right = _gather(logits, x + 1, y)
    up = _gather(logits, x, y - 1)
    down = _gather(logits, x, y + 1)
    interior_x = (x > 0) & (x < width - 1)
    interior_y = (y > 0) & (y < height - 1)
    x_float = x.float() + 0.25 * torch.sign(right - left) * interior_x
    y_float = y.float() + 0.25 * torch.sign(down - up) * interior_y
    coordinates = torch.stack([x_float, y_float], dim=-1)
    return coordinates.view(batch, landmarks, 2), torch.sigmoid(peak_value)


def _gather(logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    height, width = logits.shape[-2:]
    x = x.clamp(0, width - 1)
    y = y.clamp(0, height - 1)
    index = (y * width + x).unsqueeze(-1)
    return logits.flatten(2).gather(-1, index).squeeze(-1)
