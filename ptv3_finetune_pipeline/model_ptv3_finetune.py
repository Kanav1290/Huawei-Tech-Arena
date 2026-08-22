import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

POINTCEPT_ROOT = str(Path(__file__).resolve().parent / "Pointcept")
if POINTCEPT_ROOT not in sys.path:
    sys.path.insert(0, POINTCEPT_ROOT)

from pointcept.models.point_transformer_v3.point_transformer_v3m1_base import PointTransformerV3
from pointcept.models.utils.structure import Point

CONTOUR_SIZES = {
    "outer_helix": 25,
    "concha": 30,
    "inner_helix": 20,
    "sup_antihelix": 10,
}
N_LANDMARKS = sum(CONTOUR_SIZES.values())
PTV3_OUT_CHANNELS = 64

def build_ptv3(in_channels=4, drop_path=0.3):
    return PointTransformerV3(
        in_channels=in_channels,
        enc_channels=(32, 64, 128, 256, 384),
        enc_depths=(2, 2, 2, 6, 2),
        enc_num_head=(2, 4, 8, 16, 24),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_channels=(64, 64, 128, 256),
        dec_depths=(2, 2, 2, 2),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=drop_path,
        enable_flash=False,
    )

def make_point_object(points_batch, grid_size=0.01):
    B, N, _ = points_batch.shape
    device = points_batch.device
    xyz = points_batch[:, :, :3].reshape(-1, 3).contiguous()
    feats = points_batch[:, :, 3:].reshape(-1, 4).contiguous()
    batch = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
    offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * N
    return Point(
        coord=xyz,
        feat=feats,
        batch=batch,
        offset=offset,
        grid_size=grid_size,
    )

class PinnaLandmarkNetPTv3Finetune(nn.Module):
    def __init__(
        self,
        in_channels=4,
        heatmap_temp=10.0,
        grid_size=0.01,
        drop_path=0.1,
        pretrained_path=None,
        freeze_encoder=False,
    ):
        super().__init__()
        self.heatmap_temp = heatmap_temp
        self.grid_size = grid_size
        self.backbone = build_ptv3(in_channels=in_channels, drop_path=drop_path)
        if pretrained_path is not None:
            self._load_pretrained(pretrained_path)
        if freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False
        feat_dim = PTV3_OUT_CHANNELS
        self.heads = nn.ModuleDict()
        for name, n_pts in CONTOUR_SIZES.items():
            self.heads[name] = nn.Sequential(
                nn.Conv1d(feat_dim, 128, 1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, n_pts, 1),
            )

    def _load_pretrained(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model" in ckpt:
            state = ckpt["model"]
        else:
            state = ckpt
        state = {k.replace("module.", ""): v for k, v in state.items()}
        current_model_state = self.backbone.state_dict()
        backbone_state = {}
        for k, v in state.items():
            clean_k = k[len("backbone."):] if k.startswith("backbone.") else k
            if clean_k in current_model_state:
                if current_model_state[clean_k].shape == v.shape:
                    backbone_state[clean_k] = v
                elif clean_k == "embedding.stem.conv.weight" and len(v.shape) == 5 and v.shape[-1] > current_model_state[clean_k].shape[-1]:
                    in_c = current_model_state[clean_k].shape[-1]
                    scale_factor = (v.shape[-1] / in_c) ** 0.5
                    backbone_state[clean_k] = v[:, :, :, :, :in_c] * scale_factor
                else:
                    pass
            else:
                backbone_state[clean_k] = v
        self.backbone.load_state_dict(backbone_state, strict=False)

    def forward(self, points):
        B, N, _ = points.shape
        xyz = points[:, :, :3]
        point = make_point_object(points, grid_size=self.grid_size)
        out = self.backbone(point)
        feats = out.feat.reshape(B, N, -1).transpose(1, 2).contiguous()
        pred_landmarks = {}
        heatmaps = {}
        for name, n_pts in CONTOUR_SIZES.items():
            logits = self.heads[name](feats)
            heatmaps[name] = logits
            weights = F.softmax(logits * self.heatmap_temp, dim=2)
            coords = torch.sum(
                weights.unsqueeze(-1) * xyz.unsqueeze(1), dim=2
            )
            pred_landmarks[name] = coords
        return pred_landmarks, heatmaps

def landmark_loss(pred_dict, gt_landmarks, contour_slices):
    total_loss = 0.0
    total_count = 0
    for name, sl in contour_slices.items():
        pred = pred_dict[name]
        gt = gt_landmarks[:, sl, :]
        dist = torch.norm(pred - gt, dim=-1)
        total_loss += dist.sum()
        total_count += dist.numel()
    return total_loss / total_count

def contour_smoothness_loss(pred_dict):
    total = 0.0
    n = 0
    for name, pred in pred_dict.items():
        if pred.shape[1] < 3:
            continue
        diffs = pred[:, 1:, :] - pred[:, :-1, :]
        second_diffs = diffs[:, 1:, :] - diffs[:, :-1, :]
        total += torch.norm(second_diffs, dim=-1).mean()
        n += 1
    return total / max(n, 1)
