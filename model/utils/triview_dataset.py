"""Tri-view dataset: axial + oblique_coronal_30 + sagittal, holdout split theo subject."""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Sequence

import torch
from PIL import Image
from torchvision import transforms

_SLICE_FNAME_RE = re.compile(r"^(.+)_(\d{2})\.(png|jpg|jpeg)$", re.IGNORECASE)
_SUBJECT_ID_RE = re.compile(r"^(\d+_S_\d+)")

DEFAULT_SLICE_INDICES = (0, 1, 2, 3, 4)

# logical view name -> folder name on disk (under triview root)
DEFAULT_VIEW_DIR_MAP = {
    "axial": "axial",
    "coronal": "oblique_coronal",
    "oblique_coronal": "oblique_coronal",
    "oblique_coronal_30": "oblique_coronal_30",
    "sagittal": "sagittalAD",
    "sagittalAD": "sagittalAD",
}


def parse_view_dir_map(spec: str) -> dict[str, str]:
    """axial:axial,oblique_coronal_30:coronal-30,sagittal:satigal"""
    out = dict(DEFAULT_VIEW_DIR_MAP)
    if not (spec or "").strip():
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --view-dirs segment {part!r} (expected name:folder)")
        name, folder = part.split(":", 1)
        out[name.strip()] = folder.strip()
    return out


def patient_id_from_scan_prefix(prefix: str) -> str:
    m = _SUBJECT_ID_RE.match(prefix or "")
    return m.group(1) if m else prefix


def load_holdout_subjects(splits_json: str, phase: str) -> set[str]:
    with open(splits_json, "r", encoding="utf-8") as f:
        splits = json.load(f)
    if phase not in splits:
        raise KeyError(f"Phase {phase!r} not in {splits_json}; keys={list(splits.keys())}")
    return set(splits[phase])


def build_triview_transform(is_training: bool, img_size: int, mean, std, crop_pct: float = 1.0):
    mean = list(mean)
    std = list(std)
    normalize = transforms.Normalize(mean=mean, std=std)
    if is_training:
        # Brain MRI has a fixed canonical orientation (RAS-resampled).
        # Use MILD augmentation only — large rotations/crops destroy the
        # anatomical spatial prior (hippocampus location is diagnostic).
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            normalize,
        ])
    resize = int(round(img_size / crop_pct)) if crop_pct else img_size
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])


class TriViewSliceDataset(torch.utils.data.Dataset):
    """
    Layout:
      {root}/{view_dir}/{split}/{CN|MCI|AD}/{scan_prefix}_{00..04}.png

    Output: (num_views, slices_per_view, C, H, W)
    """

    DEFAULT_VIEWS = ("axial", "oblique_coronal_30", "sagittal")

    def __init__(
        self,
        root: str,
        split: str = "train",
        view_names: Sequence[str] = DEFAULT_VIEWS,
        view_dir_map: dict[str, str] | None = None,
        slice_indices: Sequence[int] | None = None,
        class_to_idx: dict | None = None,
        transform: transforms.Compose | None = None,
        subject_ids: set[str] | None = None,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.view_names = tuple(view_names)
        vmap = view_dir_map or DEFAULT_VIEW_DIR_MAP
        self._view_fs: list[str] = []
        for v in self.view_names:
            if v not in vmap:
                raise ValueError(f"Unknown view {v!r}; known={sorted(vmap.keys())}")
            self._view_fs.append(vmap[v])

        idxs = tuple(slice_indices if slice_indices is not None else DEFAULT_SLICE_INDICES)
        if not idxs:
            raise ValueError("slice_indices must be non-empty")
        self.slice_indices = idxs
        self.transform = transform
        self.subject_ids = subject_ids

        ref_view = self._view_fs[0]
        ref_split = os.path.join(root, ref_view, split)
        if not os.path.isdir(ref_split):
            raise FileNotFoundError(f"Missing tri-view split dir: {ref_split}")
        class_dirs = sorted(
            d for d in os.listdir(ref_split)
            if os.path.isdir(os.path.join(ref_split, d))
        )
        if class_to_idx is not None:
            self.class_to_idx = dict(class_to_idx)
        else:
            order = ["CN", "MCI", "AD"]
            ordered = [c for c in order if c in class_dirs]
            ordered += sorted(c for c in class_dirs if c not in order)
            self.class_to_idx = {c: i for i, c in enumerate(ordered)}
        self.classes = list(self.class_to_idx.keys())

        self.samples: list[tuple[str, str, int]] = []
        self.targets: list[int] = []
        for cls in class_dirs:
            if cls not in self.class_to_idx:
                continue
            label = self.class_to_idx[cls]
            ref_dir = os.path.join(root, ref_view, split, cls)
            prefixes: set[str] = set()
            for fname in os.listdir(ref_dir):
                m = _SLICE_FNAME_RE.match(fname)
                if not m:
                    continue
                prefix = m.group(1)
                if self.subject_ids is not None:
                    pid = patient_id_from_scan_prefix(prefix)
                    if pid not in self.subject_ids:
                        continue
                prefixes.add(prefix)

            for prefix in sorted(prefixes):
                req_fnames = [f"{prefix}_{i:02d}.png" for i in self.slice_indices]
                if not all(os.path.isfile(os.path.join(ref_dir, fn)) for fn in req_fnames):
                    continue
                if not all(
                    os.path.isfile(os.path.join(root, vfs, split, cls, fn))
                    for fn in req_fnames
                    for vfs in self._view_fs
                ):
                    continue
                self.samples.append((cls, prefix, label))
                self.targets.append(label)

        if not self.samples:
            raise RuntimeError(
                f"No tri-view samples under {root} split={split} views={self.view_names} "
                f"(dirs={self._view_fs}). Cần đủ 3 view cùng prefix scan trên mọi view."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cls, prefix, label = self.samples[idx]
        tensors_view = []
        for vfs in self._view_fs:
            stack = []
            for i in self.slice_indices:
                fn = f"{prefix}_{i:02d}.png"
                path = os.path.join(self.root, vfs, self.split, cls, fn)
                img = Image.open(path).convert("RGB")
                if self.transform is not None:
                    img = self.transform(img)
                stack.append(img)
            tensors_view.append(torch.stack(stack, dim=0))
        return torch.stack(tensors_view, dim=0), label


def create_htfv_loaders(args, data_config, logger=None):
    """DataLoaders for HTFVMamba2Vision + holdout_splits JSON."""
    view_names = [v.strip() for v in args.view_names.split(",") if v.strip()]
    view_dir_map = parse_view_dir_map(getattr(args, "view_dirs", "") or "")
    slice_idx = tuple(
        int(x) for x in (getattr(args, "fusion_slice_indices", "0,1,2,3,4") or "0,1,2,3,4").split(",")
        if x.strip() != ""
    )
    splits_json = os.path.abspath(args.holdout_splits_json)
    train_subjects = load_holdout_subjects(splits_json, "train")
    val_subjects = load_holdout_subjects(splits_json, "val")

    img_size = data_config["input_size"][-1]
    train_tf = build_triview_transform(
        True, img_size, data_config["mean"], data_config["std"], args.crop_pct)
    val_tf = build_triview_transform(
        False, img_size, data_config["mean"], data_config["std"], args.crop_pct)

    root = args.data_dir
    dataset_train = TriViewSliceDataset(
        root=root,
        split=args.train_split,
        view_names=view_names,
        view_dir_map=view_dir_map,
        slice_indices=slice_idx,
        transform=train_tf,
        subject_ids=train_subjects,
    )
    dataset_eval = TriViewSliceDataset(
        root=root,
        split=args.val_split,
        view_names=view_names,
        view_dir_map=view_dir_map,
        slice_indices=slice_idx,
        class_to_idx=dataset_train.class_to_idx,
        transform=val_tf,
        subject_ids=val_subjects,
    )

    if logger:
        logger.info(
            "HTFV tri-view: root=%s  splits=%s  views=%s  dirs=%s  slices=_%s  "
            "train_scans=%d (subjects=%d)  val_scans=%d (subjects=%d)",
            root,
            splits_json,
            view_names,
            [view_dir_map[v] for v in view_names],
            ",".join(f"{i:02d}" for i in slice_idx),
            len(dataset_train),
            len(train_subjects),
            len(dataset_eval),
            len(val_subjects),
        )

    train_sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset_train)
        if args.distributed else None
    )
    val_sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset_eval, shuffle=False)
        if args.distributed else None
    )

    loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    loader_eval = torch.utils.data.DataLoader(
        dataset_eval,
        batch_size=args.validation_batch_size or args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )
    return loader_train, loader_eval, dataset_train, dataset_eval
