from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract


class Pinna2DDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        contract: ProjectionDatasetContract,
        augment: bool = False,
        max_shift: int = 8,
        depth_noise_std: float = 0.01,
        mask_dropout: float = 0.01,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"invalid split: {split}")
        self.root = Path(root)
        self.split = split
        self.contract = contract
        self.augment = augment
        self.max_shift = int(max_shift)
        self.depth_noise_std = float(depth_noise_std)
        self.mask_dropout = float(mask_dropout)
        self.files = sorted((self.root / split).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no .npz samples found in {self.root / split}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        path = self.files[index]
        with np.load(path, allow_pickle=False) as sample:
            image = torch.from_numpy(sample["image"].astype(np.float32, copy=True))
            pixels = torch.from_numpy(
                sample["landmark_pixels"].astype(np.float32, copy=True)
            )
            xz_mm = torch.from_numpy(
                sample["landmark_xz_mm"].astype(np.float32, copy=True)
            )
            xyz_mm = torch.from_numpy(
                sample["landmarks_xyz_mm"].astype(np.float32, copy=True)
            )
            subject_id = sample["subject_id"].item()
            side = sample["side"].item()
            stored_split = sample["split"].item()
            contract_version = int(sample["contract_version"].item())

        self._validate_sample(
            path,
            image,
            pixels,
            xz_mm,
            xyz_mm,
            stored_split,
            contract_version,
        )
        if self.augment:
            image, pixels = self._augment(image, pixels)

        height, width = self.contract.image_size
        pixel_scale = torch.tensor([width - 1, height - 1], dtype=torch.float32)
        return {
            "image": image,
            "landmark_pixels": pixels,
            "landmark_pixels_normalized": pixels / pixel_scale,
            "landmark_xz_mm": xz_mm,
            "landmarks_xyz_mm": xyz_mm,
            "subject_id": subject_id,
            "side": side,
            "split": stored_split,
            "path": str(path),
        }

    def _validate_sample(
        self,
        path: Path,
        image: torch.Tensor,
        pixels: torch.Tensor,
        xz_mm: torch.Tensor,
        xyz_mm: torch.Tensor,
        stored_split: str,
        contract_version: int,
    ) -> None:
        expected_image = (2, *self.contract.image_size)
        expected_landmarks = (self.contract.landmark_count, 2)
        if tuple(image.shape) != expected_image:
            raise ValueError(f"invalid image shape in {path}: {tuple(image.shape)}")
        if tuple(pixels.shape) != expected_landmarks:
            raise ValueError(f"invalid pixel target shape in {path}: {tuple(pixels.shape)}")
        if tuple(xz_mm.shape) != expected_landmarks:
            raise ValueError(f"invalid X/Z target shape in {path}: {tuple(xz_mm.shape)}")
        if tuple(xyz_mm.shape) != (self.contract.landmark_count, 3):
            raise ValueError(f"invalid XYZ target shape in {path}: {tuple(xyz_mm.shape)}")
        if stored_split != self.split:
            raise ValueError(f"sample split {stored_split!r} does not match {self.split!r}")
        if contract_version != self.contract.schema_version:
            raise ValueError(f"contract version mismatch in {path}")
        for name, value in (
            ("image", image),
            ("landmark_pixels", pixels),
            ("landmark_xz_mm", xz_mm),
            ("landmarks_xyz_mm", xyz_mm),
        ):
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values in {path}")
        if not torch.all((image[1] == 0) | (image[1] == 1)):
            raise ValueError(f"valid-mask channel is not binary in {path}")

    def _augment(
        self,
        image: torch.Tensor,
        pixels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image = image.clone()
        pixels = pixels.clone()
        height, width = image.shape[-2:]

        min_u, min_v = pixels.min(dim=0).values
        max_u, max_v = pixels.max(dim=0).values
        dx_low = max(-self.max_shift, int(torch.ceil(-min_u).item()))
        dx_high = min(self.max_shift, int(torch.floor(width - 1 - max_u).item()))
        dy_low = max(-self.max_shift, int(torch.ceil(-min_v).item()))
        dy_high = min(self.max_shift, int(torch.floor(height - 1 - max_v).item()))
        dx = _randint_inclusive(dx_low, dx_high)
        dy = _randint_inclusive(dy_low, dy_high)
        if dx or dy:
            image = _translate_without_wrap(image, dx, dy)
            pixels[:, 0] += dx
            pixels[:, 1] += dy

        depth = image[0]
        mask = image[1]
        scale = 0.95 + 0.10 * torch.rand(())
        offset = -0.02 + 0.04 * torch.rand(())
        noise = torch.randn_like(depth) * self.depth_noise_std
        depth = torch.clamp(depth * scale + offset + noise, 0.0, 1.0) * mask

        if self.mask_dropout > 0:
            dropped = (torch.rand_like(mask) < self.mask_dropout) & (mask > 0)
            mask = mask.clone()
            mask[dropped] = 0
            depth[dropped] = 0
        image[0] = depth
        image[1] = mask
        return image, pixels


def _randint_inclusive(low: int, high: int) -> int:
    if low > high:
        return 0
    return int(torch.randint(low, high + 1, ()).item())


def _translate_without_wrap(
    tensor: torch.Tensor,
    dx: int,
    dy: int,
) -> torch.Tensor:
    result = torch.zeros_like(tensor)
    height, width = tensor.shape[-2:]
    copy_width = width - abs(dx)
    copy_height = height - abs(dy)
    if copy_width <= 0 or copy_height <= 0:
        return result

    source_x = max(0, -dx)
    source_y = max(0, -dy)
    destination_x = max(0, dx)
    destination_y = max(0, dy)
    result[
        ...,
        destination_y:destination_y + copy_height,
        destination_x:destination_x + copy_width,
    ] = tensor[
        ...,
        source_y:source_y + copy_height,
        source_x:source_x + copy_width,
    ]
    return result
