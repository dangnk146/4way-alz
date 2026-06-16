"""FEA / MFF blocks (Huang et al., Information Fusion) — shared by HTFVMamba2Vision.

SliceMamba2FEA: Mamba2 bidirectional scan along slice axis (cross-slice modeling).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimAM(nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = max(x.shape[2] * x.shape[3] - 1, 1)
        mean = x.mean(dim=(2, 3), keepdim=True)
        var_term = (x - mean).pow(2)
        e_inv = var_term / (4.0 * (var_term.sum(dim=(2, 3), keepdim=True) / n + self.eps)) + 0.5
        return x * torch.sigmoid(e_inv)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(F.adaptive_avg_pool2d(x, 1))


class HBABlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.simam = SimAM()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention()
        self.se = SEBlock(channels, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.simam(x)
        x2 = self.bn(self.conv1(x1))
        x3 = self.ca(x2) * x2
        x4 = self.sa(x2) * x2
        x5 = (x3 + x4) * torch.sigmoid(x1)
        x6 = self.se(x5)
        return x1 + x6


class CBAMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x) * x
        return self.sa(x) * x


class SRMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels * 2, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        # LayerNorm works with batch_size=1; BatchNorm1d does not.
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        flat = x.view(b, c, -1)
        z = torch.cat([flat.mean(dim=-1), flat.std(dim=-1, unbiased=False)], dim=1)
        s = self.fc2(F.relu(self.fc1(z), inplace=True))
        s = torch.sigmoid(self.norm(s)).view(b, c, 1, 1)
        return x * s


class FiveSliceFEA(nn.Module):
    """
    Per-view fusion of S slices on stage-4 maps (B, S, C, H, W) → (B, C, H, W).
    HBA on each slice, concat S×C channels, 1×1 conv.
    """

    def __init__(self, channels: int, num_slices: int = 5, reduction: int = 16):
        super().__init__()
        self.num_slices = num_slices
        self.hba = HBABlock(channels, reduction=reduction)
        fused_c = channels * num_slices
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_c, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, c, h, w = x.shape
        if s != self.num_slices:
            raise ValueError(f"Expected {self.num_slices} slices, got {s}")
        y = x.view(b * s, c, h, w)
        y = self.hba(y)
        y = y.view(b, s * c, h, w)
        return self.fuse(y)


class SliceMamba2FEA(nn.Module):
    """
    Mamba2 bidirectional scan along the slice axis for cross-slice modeling.

    Input:  (B, S, C, H, W) — S feature maps from S slices per view.
    Output: (B, C, H, W)    — single fused feature map.

    For each spatial position (h, w), the S slice features are treated as a
    1-D sequence and scanned with Mamba2 in both directions (forward + backward).
    A learnable weighted aggregation collapses S → 1.

    This replaces FiveSliceFEA's independent-per-slice HBA + concat approach with
    genuine sequential modeling across slices.
    """

    def __init__(
        self,
        channels: int,
        num_slices: int = 30,
        depth: int = 2,
        bidirectional: bool = True,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 1,
        headdim: int = 64,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.num_slices = num_slices
        self.channels = channels
        self.bidirectional = bidirectional

        # Lazy import to avoid circular dependency
        from .mamba2vision import Mamba2VisionMixer

        self.pre_norm = nn.LayerNorm(channels)
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            blk = nn.ModuleDict({
                "norm": nn.LayerNorm(channels),
                "fwd": Mamba2VisionMixer(
                    d_model=channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    headdim=headdim,
                    chunk_size=chunk_size,
                ),
            })
            if bidirectional:
                blk["bwd"] = Mamba2VisionMixer(
                    d_model=channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    headdim=headdim,
                    chunk_size=chunk_size,
                )
            self.blocks.append(blk)

        # Learnable slice aggregation weights
        self.agg_weight = nn.Parameter(torch.zeros(num_slices))
        self.post_norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, C, H, W = x.shape
        if S != self.num_slices:
            raise ValueError(f"Expected {self.num_slices} slices, got {S}")

        # (B, S, C, H, W) → (B*H*W, S, C): scan along slice axis per spatial position
        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, S, C)
        x = self.pre_norm(x)

        for blk in self.blocks:
            residual = x
            h = blk["norm"](x)
            y = blk["fwd"](h)
            if self.bidirectional and "bwd" in blk:
                y = y + blk["bwd"](torch.flip(h, [1])).flip([1])
            x = residual + y

        # Weighted aggregation across slices: (B*H*W, S, C) → (B*H*W, C)
        w = torch.softmax(self.agg_weight, dim=0)  # (S,)
        x = (x * w.view(1, S, 1)).sum(dim=1)  # (B*H*W, C)
        x = self.post_norm(x)

        # Reshape back to spatial: (B, C, H, W)
        return x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()


class MFFModule(nn.Module):
    """Tri-view fusion on stage-4 spatial maps (Algorithm 2)."""

    def __init__(
        self,
        channels: int,
        gamma1: float = 0.2,
        gamma2: float = 0.4,
        gamma3: float = 0.6,
    ):
        super().__init__()
        self.cbam_axial = CBAMBlock(channels)
        self.cbam_oblique = CBAMBlock(channels)
        self.cbam_sagittal = CBAMBlock(channels)
        self.hba_axial = HBABlock(channels)
        self.hba_oblique = HBABlock(channels)
        self.hba_sagittal = HBABlock(channels)
        self.srm_axial = SRMBlock(channels)
        self.srm_oblique = SRMBlock(channels)
        self.srm_sagittal = SRMBlock(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop1 = nn.Dropout(p=gamma1)
        self.drop2 = nn.Dropout(p=gamma2)
        self.drop3 = nn.Dropout(p=gamma3)

    def forward(self, xa: torch.Tensor, xo: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        xa = self.hba_axial(self.cbam_axial(xa))
        xo = self.hba_oblique(self.cbam_oblique(xo))
        xs = self.hba_sagittal(self.cbam_sagittal(xs))
        xa = self.srm_axial(xa)
        xo = self.srm_oblique(xo)
        xs = self.srm_sagittal(xs)
        v1 = self.drop1(torch.flatten(self.pool(xa), 1))
        v2 = self.drop2(torch.flatten(self.pool(xo), 1))
        v3 = self.drop3(torch.flatten(self.pool(xs), 1))
        return torch.cat([v1, v2, v3], dim=1)
