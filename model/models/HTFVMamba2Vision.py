"""
HTFV-Mamba2Vision: tri-view × 5 slices.

Pipeline (aligned with MultiviewMambaFusion / mamba2fusion):
  1. Three MambaVision encoders → stage-4 maps per slice (7×7 @ 640-D for T2).
  2. FiveSliceFEA per view: learn cross-slice relations on spatial maps.
  3. MFFModule: fuse axial / oblique / sagittal feature maps.
  4. Optional Mamba2 mixer on 3 view tokens before classifier.
"""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.registry import register_model

from .fusion_modules import FiveSliceFEA, SliceMamba2FEA, MFFModule
from .mamba2vision import MambaVision, Mamba2VisionMixer
from .registry import register_pip_model


def _cuda_amp_disabled_context():
    if not torch.cuda.is_available():
        return nullcontext()
    try:
        return torch.amp.autocast("cuda", enabled=False)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=False)


class MambaVisionStage4Encoder(nn.Module):
    """MambaVision backbone: stage-4 feature map (after norm, before GAP)."""

    def __init__(
        self,
        in_chans: int = 3,
        dim: int = 80,
        in_dim: int = 32,
        depths=(1, 3, 8, 4),
        num_heads=(2, 4, 8, 16),
        window_size=(8, 8, 14, 7),
        mlp_ratio: int = 4,
        drop_path_rate: float = 0.2,
        mamba2_expand: int = 2,
    ):
        super().__init__()
        self.backbone = MambaVision(
            dim=dim,
            in_dim=in_dim,
            depths=list(depths),
            window_size=list(window_size),
            mlp_ratio=mlp_ratio,
            num_heads=list(num_heads),
            in_chans=in_chans,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            mamba2_expand=mamba2_expand,
        )

    @property
    def feature_dim(self) -> int:
        return int(self.backbone.norm.num_features)

    def forward_stage4(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(x)
        for level in self.backbone.levels:
            x = level(x)
        return self.backbone.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_stage4(x)
        return torch.flatten(F.adaptive_avg_pool2d(fmap, 1), 1)


class SliceMambaFEA(nn.Module):
    """
    Optional Mamba2 over S slice descriptors (GAP per slice), then FiveSliceFEA on full maps.
    """

    def __init__(
        self,
        channels: int,
        num_slices: int = 5,
        slice_mamba_depth: int = 1,
        reduction: int = 16,
    ):
        super().__init__()
        self.fea = FiveSliceFEA(channels, num_slices=num_slices, reduction=reduction)
        self.slice_mamba_depth = int(slice_mamba_depth)
        if self.slice_mamba_depth > 0:
            self.slice_norm = nn.LayerNorm(channels)
            self.slice_mixer = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(channels),
                        Mamba2VisionMixer(d_model=channels),
                    )
                    for _ in range(self.slice_mamba_depth)
                ]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, C, H, W)
        if self.slice_mamba_depth > 0:
            b, s, c, h, w = x.shape
            tok = F.adaptive_avg_pool2d(x.reshape(b * s, c, h, w), 1).view(b, s, c)
            y = self.slice_norm(tok)
            for blk in self.slice_mixer:
                y = y + blk[1](blk[0](y))
            tok = y
            x = x + tok.unsqueeze(-1).unsqueeze(-1)
        return self.fea(x)


class ViewMambaFusion(nn.Module):
    """Mamba2 over 3 view vectors (after MFF), before linear head."""

    def __init__(self, feat_dim: int, depth: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pre = nn.LayerNorm(feat_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(feat_dim),
                    Mamba2VisionMixer(d_model=feat_dim),
                )
                for _ in range(max(1, depth))
            ]
        )
        self.post = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, v1: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([v1, v2, v3], dim=1)
        y = self.pre(tokens)
        for blk in self.blocks:
            y = tokens + blk[1](blk[0](y))
            tokens = y
        tokens = self.post(tokens + self.drop(y))
        return torch.flatten(tokens, 1)


class HTFVMamba2Vision(nn.Module):
    """
    Hierarchical Tri-view Fusion Mamba2Vision.

    Input: (B, 3, S, C, H, W) or (B, 3*S, C, H, W) — axial | coronal | sagittal.

    Manifest mode (separate tissues): S = N_anatomy × 3 (e.g. 10×3=30), C=1 (gm/wm/csf
    as separate grayscale images, not merged RGB).
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_chans: int = 1,
        slices_per_view: int = 30,
        encoder_dim: int = 80,
        encoder_in_dim: int = 32,
        encoder_depths=(1, 3, 8, 4),
        encoder_heads=(2, 4, 8, 16),
        encoder_windows=(8, 8, 14, 7),
        encoder_mlp_ratio: int = 4,
        drop_path_rate: float = 0.2,
        mamba2_expand: int = 2,
        slice_mamba_depth: int = 1,
        view_mamba_depth: int = 0,
        gamma1: float = 0.2,
        gamma2: float = 0.4,
        gamma3: float = 0.6,
        fc_dropout: float = 0.3,
        encoder_chunk_size: int = 6,
        encoder_checkpoint: bool = False,
        encoder_fp32: bool = False,
        slice_fea_mode: str = "mamba2",
        slice_mamba2_depth: int = 2,
        slice_mamba2_bidirectional: bool = True,
        # legacy kwargs (ignored)
        stage2_depth: int = 1,
        stage3_depth: int = 1,
        mixer_type: str = "mamba2",
        dropout: float = 0.2,
    ):
        super().__init__()
        _ = (stage2_depth, stage3_depth, mixer_type, dropout)
        self.slices_per_view = int(slices_per_view)
        self.num_views = 3
        self.total_slices = self.num_views * self.slices_per_view

        enc_kw = dict(
            in_chans=in_chans,
            dim=encoder_dim,
            in_dim=encoder_in_dim,
            depths=encoder_depths,
            num_heads=encoder_heads,
            window_size=encoder_windows,
            mlp_ratio=encoder_mlp_ratio,
            drop_path_rate=drop_path_rate,
            mamba2_expand=mamba2_expand,
        )
        self.encoder_axial = MambaVisionStage4Encoder(**enc_kw)
        self.encoder_coronal = MambaVisionStage4Encoder(**enc_kw)
        self.encoder_sagittal = MambaVisionStage4Encoder(**enc_kw)

        feat_dim = self.encoder_axial.feature_dim
        fea_kw = dict(channels=feat_dim, num_slices=self.slices_per_view)
        if slice_fea_mode == "mamba2":
            # New: Mamba2 bidirectional scan along slice axis
            mamba2_fea_kw = dict(
                channels=feat_dim,
                num_slices=self.slices_per_view,
                depth=slice_mamba2_depth,
                bidirectional=slice_mamba2_bidirectional,
            )
            self.fea_axial = SliceMamba2FEA(**mamba2_fea_kw)
            self.fea_coronal = SliceMamba2FEA(**mamba2_fea_kw)
            self.fea_sagittal = SliceMamba2FEA(**mamba2_fea_kw)
        elif slice_mamba_depth > 0:
            self.fea_axial = SliceMambaFEA(**fea_kw, slice_mamba_depth=slice_mamba_depth)
            self.fea_coronal = SliceMambaFEA(**fea_kw, slice_mamba_depth=slice_mamba_depth)
            self.fea_sagittal = SliceMambaFEA(**fea_kw, slice_mamba_depth=slice_mamba_depth)
        else:
            self.fea_axial = FiveSliceFEA(**fea_kw)
            self.fea_coronal = FiveSliceFEA(**fea_kw)
            self.fea_sagittal = FiveSliceFEA(**fea_kw)

        self.mff = MFFModule(feat_dim, gamma1=gamma1, gamma2=gamma2, gamma3=gamma3)
        fusion_dim = feat_dim * 3
        self.view_mamba_depth = int(view_mamba_depth)
        if self.view_mamba_depth > 0:
            self.view_mamba = ViewMambaFusion(feat_dim, depth=self.view_mamba_depth, dropout=fc_dropout)
            self.head = nn.Linear(feat_dim * 3, num_classes)
        else:
            self.view_mamba = None
            self.head = nn.Linear(fusion_dim, num_classes)
        self.fc_drop = nn.Dropout(fc_dropout)
        self.encoder_chunk_size = max(1, int(encoder_chunk_size))
        self.encoder_checkpoint = bool(encoder_checkpoint)
        self.encoder_fp32 = bool(encoder_fp32)
        self._encoder_requires_grad = True
        self._encoder_fp32_once = False

    @property
    def encoder_oblique(self):
        """Alias for coronal branch (backward-compatible checkpoints)."""
        return self.encoder_coronal

    @property
    def fea_oblique(self):
        return self.fea_coronal

    def set_encoder_trainable(self, trainable: bool) -> None:
        trainable = bool(trainable)
        self._encoder_requires_grad = trainable
        for enc in (self.encoder_axial, self.encoder_coronal, self.encoder_sagittal):
            for p in enc.parameters():
                p.requires_grad = trainable

    def ensure_fp32_encoders(self) -> None:
        for enc in (self.encoder_axial, self.encoder_coronal, self.encoder_sagittal):
            enc.float()

    def _parse_input(self, x: torch.Tensor):
        if x.dim() == 6:
            b, v, s, c, h, w = x.shape
            if v != self.num_views or s != self.slices_per_view:
                raise ValueError(
                    f"Expected (B,{self.num_views},{self.slices_per_view},C,H,W), got {tuple(x.shape)}"
                )
            return x[:, 0], x[:, 1], x[:, 2]
        if x.dim() == 5:
            b, t, c, h, w = x.shape
            if t != self.total_slices:
                raise ValueError(f"Expected (B,{self.total_slices},C,H,W), got {tuple(x.shape)}")
            n = self.slices_per_view
            return x[:, 0:n], x[:, n : 2 * n], x[:, 2 * n : 3 * n]
        raise ValueError("Input must be (B,3,S,C,H,W) or (B,15,C,H,W)")

    def _encode_view_stacked(
        self, x_view: torch.Tensor, encoder: MambaVisionStage4Encoder
    ) -> torch.Tensor:
        """(B, S, C, H, W) → (B, S, F, H', W') stage-4 maps.

        Encodes ``encoder_chunk_size`` slices at a time to limit VRAM (30 tissues
        × batch would OOM on ~12GB GPUs if run as one flat batch).
        """
        b, s, c, h, w = x_view.shape
        chunk = min(self.encoder_chunk_size, s)
        parts: list[torch.Tensor] = []
        use_ckpt = self.training and self.encoder_checkpoint and chunk < s

        for start in range(0, s, chunk):
            end = min(start + chunk, s)
            n = end - start
            flat = x_view[:, start:end].reshape(b * n, c, h, w)
            if self.encoder_fp32:
                flat = flat.float()

            if use_ckpt:
                from torch.utils.checkpoint import checkpoint

                fmap = checkpoint(
                    encoder.forward_stage4,
                    flat,
                    use_reentrant=False,
                )
            else:
                fmap = encoder.forward_stage4(flat)

            _, fc, fh, fw = fmap.shape
            parts.append(fmap.view(b, n, fc, fh, fw))

        return torch.cat(parts, dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        xa, xo, xs = self._parse_input(x)

        enc_ctx = _cuda_amp_disabled_context() if self.encoder_fp32 else nullcontext()
        with enc_ctx:
            if self.encoder_fp32 and not self._encoder_fp32_once:
                self.ensure_fp32_encoders()
                self._encoder_fp32_once = True
                for enc in (self.encoder_axial, self.encoder_coronal, self.encoder_sagittal):
                    for p in enc.parameters():
                        p.requires_grad = self._encoder_requires_grad
            fa = self._encode_view_stacked(xa, self.encoder_axial)
            fo = self._encode_view_stacked(xo, self.encoder_coronal)
            fs = self._encode_view_stacked(xs, self.encoder_sagittal)

        fa = self.fea_axial(fa)
        fo = self.fea_coronal(fo)
        fs = self.fea_sagittal(fs)

        h = self.mff(fa, fo, fs)
        if self.view_mamba is not None:
            c = h.shape[1] // 3
            h = self.view_mamba(h[:, :c], h[:, c : 2 * c], h[:, 2 * c :])
        return self.fc_drop(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class HTFVSharedEncoder(nn.Module):
    """
    HTFV variant with a SINGLE shared MambaVisionStage4Encoder for all 3 views.

    Architecture:
      1. One shared encoder → stage-4 feature maps for ALL slices (any view).
      2. Three separate SliceMamba2FEA modules (one per view) for cross-slice modeling.
      3. MFFModule: fuse axial / oblique / sagittal spatial maps.
      4. Optional ViewMambaFusion before linear head.

    This allows loading a pretrained mamba2vision_T2 checkpoint (e.g. from 12-class
    multi-view training) directly into the shared encoder, since all views used the
    same backbone weights anyway.
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_chans: int = 3,
        slices_per_view: int = 20,
        encoder_dim: int = 80,
        encoder_in_dim: int = 32,
        encoder_depths=(1, 3, 11, 4),
        encoder_heads=(2, 4, 8, 16),
        encoder_windows=(8, 8, 14, 7),
        encoder_mlp_ratio: int = 4,
        drop_path_rate: float = 0.2,
        mamba2_expand: int = 2,
        slice_mamba_depth: int = 0,
        view_mamba_depth: int = 0,
        gamma1: float = 0.2,
        gamma2: float = 0.4,
        gamma3: float = 0.6,
        fc_dropout: float = 0.3,
        encoder_chunk_size: int = 4,
        encoder_checkpoint: bool = False,
        encoder_fp32: bool = False,
        slice_fea_mode: str = "mamba2",
        slice_mamba2_depth: int = 2,
        slice_mamba2_bidirectional: bool = True,
        # legacy kwargs (ignored)
        stage2_depth: int = 1,
        stage3_depth: int = 1,
        mixer_type: str = "mamba2",
        dropout: float = 0.2,
    ):
        super().__init__()
        _ = (stage2_depth, stage3_depth, mixer_type, dropout, slice_mamba_depth)
        self.slices_per_view = int(slices_per_view)
        self.num_views = 3
        self.total_slices = self.num_views * self.slices_per_view

        # ─── Single shared encoder ───
        self.encoder = MambaVisionStage4Encoder(
            in_chans=in_chans,
            dim=encoder_dim,
            in_dim=encoder_in_dim,
            depths=encoder_depths,
            num_heads=encoder_heads,
            window_size=encoder_windows,
            mlp_ratio=encoder_mlp_ratio,
            drop_path_rate=drop_path_rate,
            mamba2_expand=mamba2_expand,
        )

        feat_dim = self.encoder.feature_dim

        # ─── Separate SliceMamba2FEA per view (cross-slice modeling is view-specific) ───
        if slice_fea_mode == "mamba2":
            mamba2_fea_kw = dict(
                channels=feat_dim,
                num_slices=self.slices_per_view,
                depth=slice_mamba2_depth,
                bidirectional=slice_mamba2_bidirectional,
            )
            self.fea_axial = SliceMamba2FEA(**mamba2_fea_kw)
            self.fea_oblique = SliceMamba2FEA(**mamba2_fea_kw)
            self.fea_sagittal = SliceMamba2FEA(**mamba2_fea_kw)
        else:
            fea_kw = dict(channels=feat_dim, num_slices=self.slices_per_view)
            self.fea_axial = FiveSliceFEA(**fea_kw)
            self.fea_oblique = FiveSliceFEA(**fea_kw)
            self.fea_sagittal = FiveSliceFEA(**fea_kw)

        # ─── MFF + head ───
        self.mff = MFFModule(feat_dim, gamma1=gamma1, gamma2=gamma2, gamma3=gamma3)
        fusion_dim = feat_dim * 3
        self.view_mamba_depth = int(view_mamba_depth)
        if self.view_mamba_depth > 0:
            self.view_mamba = ViewMambaFusion(feat_dim, depth=self.view_mamba_depth, dropout=fc_dropout)
            self.head = nn.Linear(feat_dim * 3, num_classes)
        else:
            self.view_mamba = None
            self.head = nn.Linear(fusion_dim, num_classes)
        self.fc_drop = nn.Dropout(fc_dropout)
        self.encoder_chunk_size = max(1, int(encoder_chunk_size))
        self.encoder_checkpoint = bool(encoder_checkpoint)
        self.encoder_fp32 = bool(encoder_fp32)
        self._encoder_requires_grad = True
        self._encoder_fp32_once = False

    # Aliases for backward compat with _setup_htfv_model
    @property
    def encoder_axial(self):
        return self.encoder

    @property
    def encoder_oblique(self):
        return self.encoder

    @property
    def encoder_sagittal(self):
        return self.encoder

    def set_encoder_trainable(self, trainable: bool) -> None:
        self._encoder_requires_grad = bool(trainable)
        for p in self.encoder.parameters():
            p.requires_grad = bool(trainable)

    def ensure_fp32_encoders(self) -> None:
        self.encoder.float()

    def _parse_input(self, x: torch.Tensor):
        if x.dim() == 6:
            b, v, s, c, h, w = x.shape
            if v != self.num_views or s != self.slices_per_view:
                raise ValueError(
                    f"Expected (B,{self.num_views},{self.slices_per_view},C,H,W), got {tuple(x.shape)}"
                )
            return x[:, 0], x[:, 1], x[:, 2]
        if x.dim() == 5:
            b, t, c, h, w = x.shape
            if t != self.total_slices:
                raise ValueError(f"Expected (B,{self.total_slices},C,H,W), got {tuple(x.shape)}")
            n = self.slices_per_view
            return x[:, 0:n], x[:, n : 2 * n], x[:, 2 * n : 3 * n]
        raise ValueError("Input must be (B,3,S,C,H,W) or (B,3*S,C,H,W)")

    def _encode_view_stacked(self, x_view: torch.Tensor) -> torch.Tensor:
        """(B, S, C, H, W) → (B, S, F, H', W') stage-4 maps using shared encoder."""
        b, s, c, h, w = x_view.shape
        chunk = min(self.encoder_chunk_size, s)
        parts: list[torch.Tensor] = []
        use_ckpt = self.training and self.encoder_checkpoint and chunk < s

        for start in range(0, s, chunk):
            end = min(start + chunk, s)
            n = end - start
            flat = x_view[:, start:end].reshape(b * n, c, h, w)
            if self.encoder_fp32:
                flat = flat.float()

            if use_ckpt:
                from torch.utils.checkpoint import checkpoint
                fmap = checkpoint(
                    self.encoder.forward_stage4,
                    flat,
                    use_reentrant=False,
                )
            else:
                fmap = self.encoder.forward_stage4(flat)

            _, fc, fh, fw = fmap.shape
            parts.append(fmap.view(b, n, fc, fh, fw))

        return torch.cat(parts, dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        xa, xo, xs = self._parse_input(x)

        enc_ctx = _cuda_amp_disabled_context() if self.encoder_fp32 else nullcontext()
        with enc_ctx:
            if self.encoder_fp32 and not self._encoder_fp32_once:
                self.ensure_fp32_encoders()
                self._encoder_fp32_once = True
                for p in self.encoder.parameters():
                    p.requires_grad = self._encoder_requires_grad
            fa = self._encode_view_stacked(xa)
            fo = self._encode_view_stacked(xo)
            fs = self._encode_view_stacked(xs)

        fa = self.fea_axial(fa)
        fo = self.fea_oblique(fo)
        fs = self.fea_sagittal(fs)

        h = self.mff(fa, fo, fs)
        if self.view_mamba is not None:
            c = h.shape[1] // 3
            h = self.view_mamba(h[:, :c], h[:, c : 2 * c], h[:, 2 * c :])
        return self.fc_drop(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


_HTFV_INIT_PARAMS = {
    p.name
    for p in inspect.signature(HTFVMamba2Vision.__init__).parameters.values()
    if p.name != "self"
}

_HTFV_SHARED_INIT_PARAMS = {
    p.name
    for p in inspect.signature(HTFVSharedEncoder.__init__).parameters.values()
    if p.name != "self"
}


@register_pip_model
@register_model
def htfv_mamba2_vision_tiny(pretrained: bool = False, **kwargs):
    _ = pretrained
    pretrained_cfg = kwargs.pop("pretrained_cfg", None)
    kwargs.pop("default_cfg", None)
    kwargs.pop("cache_dir", None)
    model_kwargs = {k: v for k, v in kwargs.items() if k in _HTFV_INIT_PARAMS}
    model = HTFVMamba2Vision(**model_kwargs)
    if pretrained_cfg is not None:
        model.pretrained_cfg = pretrained_cfg
        model.default_cfg = pretrained_cfg
    return model


@register_pip_model
@register_model
def htfv_mamba2_vision_t2(pretrained: bool = False, **kwargs):
    """HTFV with MambaVision-T2 backbone (depths 1,3,11,4 → 640-D stage-4 maps)."""
    pretrained_cfg = kwargs.pop("pretrained_cfg", None)
    kwargs.pop("default_cfg", None)
    kwargs.pop("cache_dir", None)
    t2_kw = dict(
        encoder_dim=80,
        encoder_in_dim=32,
        encoder_depths=(1, 3, 11, 4),
        encoder_heads=(2, 4, 8, 16),
        encoder_windows=(8, 8, 14, 7),
        encoder_mlp_ratio=4,
        drop_path_rate=kwargs.pop("drop_path_rate", None) or 0.2,
        mamba2_expand=kwargs.pop("mamba2_expand", 2),
    )
    model_kwargs = {k: v for k, v in kwargs.items() if k in _HTFV_INIT_PARAMS}
    model_kwargs = {**t2_kw, **model_kwargs}
    model = HTFVMamba2Vision(**model_kwargs)
    if pretrained and pretrained_cfg is not None:
        model.pretrained_cfg = pretrained_cfg
        model.default_cfg = pretrained_cfg
    elif pretrained:
        from .mamba2vision import mamba2vision_T2
        ref = mamba2vision_T2(pretrained=True)
        ref_state = ref.state_dict()
        enc_state = {
            k: v for k, v in ref_state.items() if not k.startswith("head.")
        }
        for enc in (model.encoder_axial, model.encoder_coronal, model.encoder_sagittal):
            enc.load_state_dict(
                {"backbone." + k: v for k, v in enc_state.items()},
                strict=False,
            )
    return model


@register_pip_model
@register_model
def htfv_shared_t2(pretrained: bool = False, **kwargs):
    """
    HTFV with SHARED MambaVision-T2 encoder (1 backbone for all 3 views).

    Load from mamba2vision_T2 12-class checkpoint via --initial-checkpoint or
    --axial-ckpt (only axial-ckpt is used since there's only 1 encoder).

    Usage:
      python train.py --triview --model htfv_shared_t2 \
        --initial-checkpoint <12class_best.pth.tar> ...
    """
    pretrained_cfg = kwargs.pop("pretrained_cfg", None)
    kwargs.pop("default_cfg", None)
    kwargs.pop("cache_dir", None)
    t2_kw = dict(
        encoder_dim=80,
        encoder_in_dim=32,
        encoder_depths=(1, 3, 11, 4),
        encoder_heads=(2, 4, 8, 16),
        encoder_windows=(8, 8, 14, 7),
        encoder_mlp_ratio=4,
        drop_path_rate=kwargs.pop("drop_path_rate", None) or 0.2,
        mamba2_expand=kwargs.pop("mamba2_expand", 2),
    )
    model_kwargs = {k: v for k, v in kwargs.items() if k in _HTFV_SHARED_INIT_PARAMS}
    model_kwargs = {**t2_kw, **model_kwargs}
    model = HTFVSharedEncoder(**model_kwargs)
    if pretrained_cfg is not None:
        model.pretrained_cfg = pretrained_cfg
        model.default_cfg = pretrained_cfg
    return model
