"""Dataset: one sample = S consecutive slices from the same scan (volume).

CRITICAL: All S slices in one volume must receive the SAME spatial augmentation
(flip / rotation / crop). Otherwise the volume gets scrambled along the slice
axis and the 3D model cannot learn anything.
"""

from __future__ import annotations

import os
import random
import re
from collections import defaultdict
from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from timm.data import resolve_data_config
from timm.data.loader import fast_collate, PrefetchLoader

_SLICE_RE = re.compile(r"^(?P<scan>.+)_(\d{2})\.(png|jpg|jpeg)$", re.I)


def parse_slice_path(path: str) -> Tuple[str, int] | None:
    base = os.path.basename(path)
    m = _SLICE_RE.match(base)
    if not m:
        return None
    return m.group("scan"), int(m.group(2))


def default_slice_indices(num_slices: int = 8) -> Tuple[int, ...]:
    return tuple(range(num_slices))


# ============================================================================
# Volume-aware transforms
# Each transform samples ONE random parameter per call and applies it to all
# slices in the volume identically.
# ============================================================================
class VolumeTransform:
    """Apply identical spatial augmentation to all slices, then per-slice
    intensity normalization (mean/std).

    Input  : list of PIL.Image (RGB), length S
    Output : torch.Tensor (S, C, H, W), float, normalized
    """

    def __init__(
        self,
        img_size: int = 224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_training: bool = False,
        hflip: float = 0.5,
        rotation: float = 0.0,         # max degrees
        scale=(1.0, 1.0),              # random resized crop scale range
        ratio=(1.0, 1.0),              # aspect ratio range
        color_jitter: float = 0.0,
        crop_pct: float = 1.0,
        interpolation: str = "bicubic",
        channels: int = 3,
    ):
        self.img_size = int(img_size)
        self.channels = int(channels)
        mean_t = torch.tensor(mean, dtype=torch.float32).flatten()
        std_t = torch.tensor(std, dtype=torch.float32).flatten()
        if mean_t.numel() == 1 and self.channels > 1:
            mean_t = mean_t.expand(self.channels)
        if std_t.numel() == 1 and self.channels > 1:
            std_t = std_t.expand(self.channels)
        if mean_t.numel() != self.channels:
            mean_t = mean_t[:1].expand(self.channels)
        if std_t.numel() != self.channels:
            std_t = std_t[:1].expand(self.channels)
        self.mean = mean_t.view(self.channels, 1, 1)
        self.std = std_t.view(self.channels, 1, 1)
        self.is_training = is_training
        self.hflip = float(hflip)
        self.rotation = float(rotation)
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)
        self.color_jitter = float(color_jitter)
        self.crop_pct = float(crop_pct or 1.0)
        self.interp = {
            "bicubic": TF.InterpolationMode.BICUBIC,
            "bilinear": TF.InterpolationMode.BILINEAR,
            "nearest": TF.InterpolationMode.NEAREST,
        }.get(interpolation, TF.InterpolationMode.BICUBIC)

    def _sample_params(self, w: int, h: int):
        """Sample augmentation parameters once per volume."""
        params = {}
        if self.is_training:
            params["hflip"] = self.hflip > 0 and random.random() < self.hflip
            params["angle"] = (
                random.uniform(-self.rotation, self.rotation)
                if self.rotation > 0 else 0.0
            )
            # Random resized crop: same crop box for all slices
            if (self.scale != (1.0, 1.0)) or (self.ratio != (1.0, 1.0)):
                area = h * w
                for _ in range(10):
                    target_area = random.uniform(*self.scale) * area
                    aspect = random.uniform(*self.ratio)
                    cw = int(round((target_area * aspect) ** 0.5))
                    ch = int(round((target_area / aspect) ** 0.5))
                    if 0 < cw <= w and 0 < ch <= h:
                        ci = random.randint(0, h - ch)
                        cj = random.randint(0, w - cw)
                        params["crop"] = (ci, cj, ch, cw)
                        break
                else:
                    params["crop"] = (0, 0, h, w)
            else:
                params["crop"] = None
            # Color jitter (same for all slices)
            if self.color_jitter > 0:
                cj = self.color_jitter
                params["brightness"] = 1.0 + random.uniform(-cj, cj)
                params["contrast"] = 1.0 + random.uniform(-cj, cj)
            else:
                params["brightness"] = None
                params["contrast"] = None
        else:
            params["hflip"] = False
            params["angle"] = 0.0
            # Eval: center crop to crop_pct then resize
            if self.crop_pct < 1.0:
                ch = int(round(h * self.crop_pct))
                cw = int(round(w * self.crop_pct))
                ci = (h - ch) // 2
                cj = (w - cw) // 2
                params["crop"] = (ci, cj, ch, cw)
            else:
                params["crop"] = None
            params["brightness"] = None
            params["contrast"] = None
        return params

    def __call__(self, imgs: List[Image.Image]) -> torch.Tensor:
        assert len(imgs) > 0
        w, h = imgs[0].size
        params = self._sample_params(w, h)

        out = []
        for img in imgs:
            # 1) Crop (random or center)
            if params["crop"] is not None:
                ci, cj, ch, cw = params["crop"]
                img = TF.crop(img, ci, cj, ch, cw)
            # 2) Resize to target size (with bicubic, like timm default)
            img = TF.resize(img, [self.img_size, self.img_size], interpolation=self.interp)
            # 3) Horizontal flip
            if params["hflip"]:
                img = TF.hflip(img)
            # 4) Rotation
            if params["angle"] != 0.0:
                img = TF.rotate(img, params["angle"], interpolation=self.interp, fill=0)
            # 5) Color jitter (brightness/contrast)
            if params["brightness"] is not None:
                img = TF.adjust_brightness(img, max(0.0, params["brightness"]))
            if params["contrast"] is not None:
                img = TF.adjust_contrast(img, max(0.0, params["contrast"]))
            # 6) ToTensor + normalize
            if img.mode != "RGB" and self.channels == 3:
                img = img.convert("RGB")
            t = TF.to_tensor(img)
            if t.shape[0] != self.channels and self.channels == 1:
                t = t[:1]
            t = (t - self.mean) / self.std
            out.append(t)
        return torch.stack(out, dim=0)  # (S, C, H, W)


class ScanVolumeDataset(Dataset):
    """Groups PNGs by scan id; __getitem__ returns (S, C, H, W) + label."""

    def __init__(
        self,
        root: str,
        class_to_idx: Dict[str, int],
        slice_indices: Sequence[int],
        transform: VolumeTransform | Callable | None = None,
    ):
        self.root = root
        self.class_to_idx = class_to_idx
        self.slice_indices = tuple(int(i) for i in slice_indices)
        self.transform = transform
        self.samples: List[Tuple[List[str], int]] = []
        self.classes = sorted(class_to_idx.keys(), key=lambda k: class_to_idx[k])

        n_slices = len(self.slice_indices)
        for cls_name, cls_idx in class_to_idx.items():
            cls_dir = os.path.join(root, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            found_subfolders = False
            for name in sorted(os.listdir(cls_dir)):
                vol_dir = os.path.join(cls_dir, name)
                if not os.path.isdir(vol_dir):
                    continue
                paths = [
                    os.path.join(vol_dir, f"{i:02d}.png")
                    for i in range(n_slices)
                ]
                if all(os.path.isfile(p) for p in paths):
                    self.samples.append((paths, cls_idx))
                    found_subfolders = True
            if found_subfolders:
                continue
            # Layout B (legacy flat): class/{scan}_{NN}.png
            by_scan: Dict[str, Dict[int, str]] = defaultdict(dict)
            for fname in os.listdir(cls_dir):
                path = os.path.join(cls_dir, fname)
                if not os.path.isfile(path):
                    continue
                parsed = parse_slice_path(path)
                if parsed is None:
                    continue
                scan_id, sl = parsed
                by_scan[scan_id][sl] = path
            for paths_by_sl in by_scan.values():
                if all(sl in paths_by_sl for sl in self.slice_indices):
                    paths = [paths_by_sl[sl] for sl in self.slice_indices]
                    self.samples.append((paths, cls_idx))

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def targets(self):
        return [label for _, label in self.samples]

    def __getitem__(self, index: int):
        paths, target = self.samples[index]
        imgs = [Image.open(p).convert("RGB") for p in paths]
        if isinstance(self.transform, VolumeTransform):
            volume = self.transform(imgs)
        elif self.transform is not None:
            # Legacy fallback (per-slice transform — NOT recommended)
            volume = torch.stack([self.transform(im) for im in imgs], dim=0)
        else:
            volume = torch.stack([TF.to_tensor(im) for im in imgs], dim=0)
        return volume, target


def create_volume_loaders(args, data_config, class_to_idx: Dict[str, int], logger=None):
    num_slices = int(getattr(args, "num_slices", 8))
    raw_idx = getattr(args, "slice_indices", "") or ""
    if raw_idx.strip():
        slice_indices = tuple(int(x) for x in raw_idx.split(",") if x.strip())
    else:
        slice_indices = default_slice_indices(num_slices)
    if len(slice_indices) != num_slices:
        raise ValueError(f"Need {num_slices} slice indices, got {slice_indices}")

    train_root = os.path.join(args.data_dir, args.train_split)
    val_root = os.path.join(args.data_dir, args.val_split)

    img_size = data_config["input_size"][-1]
    mean = data_config["mean"]
    std = data_config["std"]
    crop_pct = getattr(args, "crop_pct", 1.0) or 1.0

    # ---- Volume-aware augmentation: same params across all 8 slices ----
    hflip = float(getattr(args, "hflip", 0.5) or 0.0)
    rotation = float(getattr(args, "vol_rotation", 10.0))   # +-10° default
    color_jitter = float(getattr(args, "color_jitter", 0.0) or 0.0)
    scale = tuple(getattr(args, "scale", (1.0, 1.0)) or (1.0, 1.0))
    ratio = tuple(getattr(args, "ratio", (1.0, 1.0)) or (1.0, 1.0))

    train_tf = VolumeTransform(
        img_size=img_size,
        mean=mean, std=std,
        is_training=True,
        hflip=hflip,
        rotation=rotation,
        scale=scale,
        ratio=ratio,
        color_jitter=color_jitter,
        crop_pct=1.0,
        interpolation=data_config.get("interpolation", "bicubic"),
    )
    val_tf = VolumeTransform(
        img_size=img_size,
        mean=mean, std=std,
        is_training=False,
        crop_pct=crop_pct,
        interpolation=data_config.get("interpolation", "bicubic"),
    )

    dataset_train = ScanVolumeDataset(train_root, class_to_idx, slice_indices, train_tf)
    dataset_eval = ScanVolumeDataset(val_root, class_to_idx, slice_indices, val_tf)

    if logger:
        logger.info(
            "Volume dataset: %d scans/train, %d scans/val, slices=%s",
            len(dataset_train), len(dataset_eval), slice_indices,
        )
        logger.info(
            "Volume aug (training): hflip=%.2f rotation=±%.1f° scale=%s ratio=%s color_jitter=%.2f",
            hflip, rotation, scale, ratio, color_jitter,
        )
        logger.info("Volume aug applied identically to all %d slices per volume.", num_slices)

    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=not args.distributed,
        num_workers=args.workers,
        pin_memory=getattr(args, "pin_mem", True),
        drop_last=True,
    )
    loader_eval = DataLoader(
        dataset_eval,
        batch_size=args.validation_batch_size or args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=getattr(args, "pin_mem", True),
    )

    return loader_train, loader_eval, dataset_train, dataset_eval
