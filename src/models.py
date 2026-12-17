"""Backbones (timm) with a flat 26-way head or a hierarchical organ+subtype head."""
import timm
import torch
import torch.nn as nn


class CancerNet(nn.Module):
    def __init__(self, arch: str, n_sub: int, n_organ: int, hierarchical: bool = False,
                 pretrained: bool = True, drop: float = 0.2):
        super().__init__()
        self.arch, self.hierarchical = arch, hierarchical
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.drop = nn.Dropout(drop)
        self.head_sub = nn.Linear(d, n_sub)
        self.head_organ = nn.Linear(d, n_organ) if hierarchical else None

    def embed(self, x):
        return self.backbone(x)  # pooled features, (B, d)

    def forward(self, x):
        f = self.drop(self.embed(x))
        return self.head_sub(f), (self.head_organ(f) if self.hierarchical else None)

    # ---- helpers for Grad-CAM ------------------------------------------------
    def feature_map(self, x):
        """Spatial features as (B, C, H, W) for CNNs and Swin-style (NHWC) models."""
        fm = self.backbone.forward_features(x)
        if fm.ndim == 4 and fm.shape[-1] == self.backbone.num_features and fm.shape[1] != fm.shape[-1]:
            fm = fm.permute(0, 3, 1, 2)
        return fm

    def head_from_map(self, fm):
        bb = self.backbone
        if fm.ndim == 4 and hasattr(bb, "forward_head"):
            # timm swin expects NHWC
            if "swin" in self.arch:
                fm = fm.permute(0, 2, 3, 1)
            f = bb.forward_head(fm, pre_logits=True)
        else:
            f = fm.mean((2, 3))
        return self.head_sub(f)


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6
