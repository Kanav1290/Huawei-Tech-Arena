from __future__ import annotations

import torch
import torch.nn.functional as F

from pipeline_2d.heatmaps import (
    focal_heatmap_loss,
    gaussian_heatmaps,
    soft_argmax_2d,
)


CONTOUR_SLICES = (
    slice(0, 25),
    slice(25, 55),
    slice(55, 75),
    slice(75, 85),
)


def landmark_loss(
    outputs: dict[str, torch.Tensor],
    landmark_pixels: torch.Tensor,
    sigma: float = 2.5,
    coordinate_weight: float = 10.0,
    auxiliary_weight: float = 0.25,
    shape_weight: float = 1.0,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    main = outputs["main"]
    height, width = main.shape[-2:]
    target = gaussian_heatmaps(landmark_pixels, (height, width), sigma)
    heatmap = focal_heatmap_loss(main, target)

    predicted_normalized = soft_argmax_2d(main, temperature=temperature)
    scale = landmark_pixels.new_tensor([width - 1, height - 1])
    target_normalized = landmark_pixels / scale
    coordinate = F.smooth_l1_loss(
        predicted_normalized,
        target_normalized,
        beta=0.01,
    )
    shape = _contour_shape_loss(predicted_normalized, target_normalized)

    auxiliary = main.new_zeros(())
    if "aux_quarter" in outputs and auxiliary_weight > 0:
        aux = outputs["aux_quarter"]
        aux_height, aux_width = aux.shape[-2:]
        aux_scale = landmark_pixels.new_tensor(
            [(aux_width - 1) / (width - 1), (aux_height - 1) / (height - 1)]
        )
        aux_pixels = landmark_pixels * aux_scale
        aux_sigma = sigma * float(aux_width) / float(width)
        aux_target = gaussian_heatmaps(
            aux_pixels,
            (aux_height, aux_width),
            max(aux_sigma, 0.75),
        )
        auxiliary = focal_heatmap_loss(aux, aux_target)

    total = (
        heatmap
        + coordinate_weight * coordinate
        + shape_weight * shape
        + auxiliary_weight * auxiliary
    )
    return total, {
        "total": total.detach(),
        "heatmap": heatmap.detach(),
        "coordinate": coordinate.detach(),
        "shape": shape.detach(),
        "auxiliary": auxiliary.detach(),
    }


def _contour_shape_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for landmark_slice in CONTOUR_SLICES:
        pred_delta = (
            prediction[:, landmark_slice, :][:, 1:, :]
            - prediction[:, landmark_slice, :][:, :-1, :]
        )
        target_delta = (
            target[:, landmark_slice, :][:, 1:, :]
            - target[:, landmark_slice, :][:, :-1, :]
        )
        losses.append(F.smooth_l1_loss(pred_delta, target_delta, beta=0.005))
    return torch.stack(losses).mean()
