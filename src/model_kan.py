import torch
import torch.nn as nn
import torch.nn.functional as F

from pointnet2_ops.pointnet2_modules import (
    PointnetSAModuleMSG,
    PointnetFPModule,
)

# Import the PyTorch KAN layer
from efficient_kan import KANLinear

CONTOUR_SIZES = {
    "outer_helix":   25,
    "concha":        30,
    "inner_helix":   20,
    "sup_antihelix": 10,
}
N_LANDMARKS = sum(CONTOUR_SIZES.values())


class KANConv1d(nn.Module):
    """
    A drop-in replacement for nn.Conv1d(kernel_size=1) that uses a KAN layer.
    Handles the tensor transposition automatically for PointNet++ compatibility.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.kan = KANLinear(in_channels, out_channels)

    def forward(self, x):
        # 1. Input x is shaped: (Batch, in_channels, Points)
        # Transpose to: (Batch, Points, in_channels) for KAN
        x = x.transpose(1, 2)
        
        # 2. Apply KAN splines
        x = self.kan(x)
        
        # 3. Transpose back to: (Batch, out_channels, Points)
        x = x.transpose(1, 2)
        
        return x


class PinnaLandmarkNet(nn.Module):
    def __init__(self, n_sample=8192, heatmap_temp=10.0):
        super().__init__()
        self.heatmap_temp = heatmap_temp

        # Base PointNet++ Encoder (Kept standard for memory efficiency)
        self.sa1 = PointnetSAModuleMSG(
            npoint=2048,
            radii=[0.05, 0.1],
            nsamples=[16, 32],
            mlps=[[4, 32, 32, 64], [4, 64, 64, 128]],
        )

        self.sa2 = PointnetSAModuleMSG(
            npoint=512,
            radii=[0.1, 0.2],
            nsamples=[16, 32],
            mlps=[[192, 64, 64, 128], [192, 128, 128, 256]],
        )

        self.sa3 = PointnetSAModuleMSG(
            npoint=128,
            radii=[0.2, 0.4],
            nsamples=[16, 32],
            mlps=[[384, 128, 128, 256], [384, 256, 256, 512]],
        )

        # Base PointNet++ Decoder
        self.fp3 = PointnetFPModule(mlp=[768 + 384, 256, 256])
        self.fp2 = PointnetFPModule(mlp=[256 + 192, 256, 128])
        self.fp1 = PointnetFPModule(mlp=[128 + 4, 128, 128, 128])

        # ==========================================
        # KAN PREDICTION HEADS
        # ==========================================
        self.heads = nn.ModuleDict()
        for name, n_pts in CONTOUR_SIZES.items():
            self.heads[name] = nn.Sequential(
                KANConv1d(128, 128),
                nn.BatchNorm1d(128),
                # Notice we removed nn.ReLU! KANs have non-linear activation built-in.
                KANConv1d(128, n_pts),
            )

    def forward(self, points):
        xyz      = points[:, :, :3].contiguous()
        features = points[:, :, 3:7].transpose(1, 2).contiguous()

        l0_xyz, l0_features = xyz, features

        l1_xyz, l1_features = self.sa1(l0_xyz, l0_features)
        l2_xyz, l2_features = self.sa2(l1_xyz, l1_features)
        l3_xyz, l3_features = self.sa3(l2_xyz, l2_features)

        l2_features = self.fp3(l2_xyz, l3_xyz, l2_features, l3_features)
        l1_features = self.fp2(l1_xyz, l2_xyz, l1_features, l2_features)
        l0_features = self.fp1(l0_xyz, l1_xyz, l0_features, l1_features)

        pred_landmarks = {}
        heatmaps       = {}

        for name, n_pts in CONTOUR_SIZES.items():
            logits = self.heads[name](l0_features)
            heatmaps[name] = logits

            weights = F.softmax(logits * self.heatmap_temp, dim=2)

            coords = torch.sum(
                weights.unsqueeze(-1) * xyz.unsqueeze(1), dim=2
            )

            pred_landmarks[name] = coords

        return pred_landmarks, heatmaps


def landmark_loss(pred_dict, gt_landmarks, contour_slices):
    total_loss  = 0.0
    total_count = 0

    for name, sl in contour_slices.items():
        pred = pred_dict[name]
        gt   = gt_landmarks[:, sl, :]

        dist = torch.norm(pred - gt, dim=-1)
        total_loss  += dist.sum()
        total_count += dist.numel()

    return total_loss / total_count


def contour_smoothness_loss(pred_dict):
    total = 0.0
    n     = 0
    for name, pred in pred_dict.items():
        if pred.shape[1] < 3:
            continue
        diffs        = pred[:, 1:, :] - pred[:, :-1, :]
        second_diffs = diffs[:, 1:, :] - diffs[:, :-1, :]
        total += torch.norm(second_diffs, dim=-1).mean()
        n += 1
    return total / max(n, 1)