"""HTFV dataset: manifest.csv + scan_splits JSON (70/15/15).

Per scan / view (no RGB merge):
  20 anatomy slices × 3 tissues (gm, wm, csf) = 60 grayscale images / branch.

Layout:
  {manifest_root}/{rel_path_scan}/axial/10_gm.png, 10_wm.png, 10_csf.png, ...

Model input per sample: (3 views, 60, 1, H, W) when using all 20 slices × 3 tissues.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .triview_dataset import parse_view_dir_map
from .volume_dataset import VolumeTransform

DEFAULT_MANIFEST_VIEW_MAP = {
    "axial": "axial",
    "coronal": "oblique_coronal",
    "sagittal": "sagittalAD",
}

TISSUE_ORDER = ("gm", "wm", "csf")
# 20 anatomy indices (00–19, full preprocessed stack per view)
DEFAULT_SLICE_INDICES = tuple(range(0, 20))

# mamba2vision/utils/this_file.py → dataset repo root (parent of mamba2vision/)
_DATASET_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def resolve_dataset_path(path: str, *, must_exist: bool = True, kind: str = "path") -> str:
    """Resolve CLI paths when train.py is run from ``mamba2vision/`` or ``dataset/``."""
    path = (path or "").strip()
    if not path:
        raise ValueError(f"Empty {kind}")

    if os.path.isabs(path):
        candidates = [path]
    else:
        cwd = os.getcwd()
        bases = [
            cwd,
            _DATASET_REPO_ROOT,
            os.path.normpath(os.path.join(cwd, "..")),
            os.path.normpath(os.path.join(_DATASET_REPO_ROOT, "..")),
        ]
        seen_bases: set[str] = set()
        candidates = []
        for base in bases:
            if base in seen_bases:
                continue
            seen_bases.add(base)
            candidates.append(os.path.normpath(os.path.join(base, path)))

    tried: list[str] = []
    for c in candidates:
        c = os.path.normpath(c)
        if c in tried:
            continue
        tried.append(c)
        if not must_exist or os.path.exists(c):
            return os.path.abspath(c)

    raise FileNotFoundError(
        f"Could not find {kind}: {path}\n"
        f"  cwd: {os.getcwd()}\n"
        f"  tried:\n    " + "\n    ".join(tried) + "\n"
        f"  hint: from mamba2vision/ use ../adni1/preprocess or an absolute path"
    )


def load_scan_splits_json(path: str, phase: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        splits = json.load(f)
    if phase not in splits:
        raise KeyError(f"Phase {phase!r} not in {path}; keys={list(splits.keys())}")
    return list(splits[phase])


def load_manifest_index(manifest_csv: str) -> Dict[str, Dict[str, str]]:
    index: Dict[str, Dict[str, str]] = {}
    with open(manifest_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().upper() != "SUCCESS":
                continue
            rel = (row.get("rel_path_scan") or "").strip().replace("\\", "/")
            if not rel:
                continue
            index[rel] = {
                "label": (row.get("label") or "").strip().upper(),
                "subject_id": (row.get("subject_id") or "").strip(),
            }
    return index


def parse_tissues(spec: str) -> Tuple[str, ...]:
    if not (spec or "").strip():
        return TISSUE_ORDER
    return tuple(t.strip().lower() for t in spec.split(",") if t.strip())


def count_images_per_view(num_anatomy_slices: int, tissues: Sequence[str]) -> int:
    return int(num_anatomy_slices) * len(tissues)


def _load_tissue_gray(view_dir: str, slice_idx: int, tissue: str) -> Image.Image:
    path = os.path.join(view_dir, f"{slice_idx:02d}_{tissue}.png")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return Image.open(path).convert("L")


def load_view_tissue_stack(
    view_dir: str,
    slice_indices: Sequence[int],
    tissues: Sequence[str] = TISSUE_ORDER,
) -> List[Image.Image]:
    """30 separate grayscale images: for each slice, gm then wm then csf."""
    imgs: List[Image.Image] = []
    for idx in slice_indices:
        for tissue in tissues:
            imgs.append(_load_tissue_gray(view_dir, idx, tissue))
    return imgs


class ManifestTriViewDataset(Dataset):
    """
    One sample = one scan.

    Output: (num_views, images_per_view, 1, H, W) with images_per_view = |slices|×|tissues|.
    """

    def __init__(
        self,
        manifest_root: str,
        rel_path_scans: Sequence[str],
        manifest_index: Dict[str, Dict[str, str]],
        view_names: Sequence[str] = ("axial", "coronal", "sagittal"),
        view_dir_map: Dict[str, str] | None = None,
        slice_indices: Sequence[int] = DEFAULT_SLICE_INDICES,
        tissues: Sequence[str] = TISSUE_ORDER,
        class_to_idx: Dict[str, int] | None = None,
        transform: VolumeTransform | None = None,
    ):
        super().__init__()
        self.manifest_root = manifest_root
        self.view_names = tuple(view_names)
        self.tissues = tuple(tissues)
        self.images_per_view = count_images_per_view(len(slice_indices), self.tissues)

        vmap = view_dir_map or DEFAULT_MANIFEST_VIEW_MAP
        self._view_dirs = []
        for v in self.view_names:
            if v not in vmap:
                raise ValueError(f"Unknown view {v!r}; known={sorted(vmap)}")
            self._view_dirs.append(vmap[v])

        self.slice_indices = tuple(slice_indices)
        if not self.slice_indices:
            raise ValueError("slice_indices must be non-empty")

        labels_seen: set[str] = set()
        pending: List[Tuple[str, str, str]] = []
        for rel in rel_path_scans:
            rel = rel.replace("\\", "/").strip()
            meta = manifest_index.get(rel)
            if not meta:
                continue
            label = meta["label"]
            scan_root = os.path.join(manifest_root, rel)
            if not os.path.isdir(scan_root):
                continue
            if not self._scan_has_all_views(scan_root):
                continue
            labels_seen.add(label)
            pending.append((rel, scan_root, label))

        if class_to_idx is not None:
            self.class_to_idx = dict(class_to_idx)
        else:
            order = ["CN", "EMCI", "MCI", "LMCI", "AD"]
            ordered = [c for c in order if c in labels_seen]
            ordered += sorted(c for c in labels_seen if c not in order)
            self.class_to_idx = {c: i for i, c in enumerate(ordered)}
        self.classes = [k for k, v in sorted(self.class_to_idx.items(), key=lambda x: x[1])]

        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.targets: List[int] = []
        for rel, scan_root, label in pending:
            if label not in self.class_to_idx:
                continue
            self.samples.append((scan_root, self.class_to_idx[label]))
            self.targets.append(self.class_to_idx[label])

        if not self.samples:
            raise RuntimeError(
                f"No manifest tri-view samples (root={manifest_root}, "
                f"requested={len(rel_path_scans)} scans)."
            )

    def _scan_has_all_views(self, scan_root: str) -> bool:
        for vfs in self._view_dirs:
            view_dir = os.path.join(scan_root, vfs)
            if not os.path.isdir(view_dir):
                return False
            for i in self.slice_indices:
                for tissue in self.tissues:
                    if not os.path.isfile(os.path.join(view_dir, f"{i:02d}_{tissue}.png")):
                        return False
        return True

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        scan_root, label = self.samples[index]
        views = []
        for vfs in self._view_dirs:
            view_dir = os.path.join(scan_root, vfs)
            imgs = load_view_tissue_stack(view_dir, self.slice_indices, self.tissues)
            if self.transform is not None:
                stack = self.transform(imgs)
            else:
                import torchvision.transforms.functional as TF
                stack = torch.stack([TF.to_tensor(im) for im in imgs], dim=0)
            views.append(stack)
        return torch.stack(views, dim=0), label


def _gray_norm_from_data_config(data_config) -> Tuple[List[float], List[float]]:
    mean = list(data_config.get("mean", (0.485,)))
    std = list(data_config.get("std", (0.229,)))
    return [float(mean[0])], [float(std[0])]


def create_manifest_htfv_loaders(args, data_config, logger=None):
    view_names = [v.strip() for v in args.view_names.split(",") if v.strip()]
    view_dir_map = dict(DEFAULT_MANIFEST_VIEW_MAP)
    if (getattr(args, "view_dirs", "") or "").strip():
        view_dir_map.update(parse_view_dir_map(args.view_dirs))

    slice_idx = tuple(
        int(x)
        for x in (
            getattr(args, "fusion_slice_indices", None)
            or ",".join(str(i) for i in DEFAULT_SLICE_INDICES)
        ).split(",")
        if x.strip() != ""
    )
    tissues = parse_tissues(getattr(args, "tissues", "gm,wm,csf"))
    images_per_view = count_images_per_view(len(slice_idx), tissues)

    splits_json = resolve_dataset_path(args.holdout_splits_json, kind="holdout splits JSON")
    manifest_root = resolve_dataset_path(
        args.manifest_root or args.data_dir,
        kind="manifest root (preprocess folder)",
    )
    manifest_csv_arg = (getattr(args, "manifest_csv", "") or "").strip()
    if manifest_csv_arg:
        manifest_csv = resolve_dataset_path(manifest_csv_arg, kind="manifest.csv")
    else:
        manifest_csv = os.path.join(manifest_root, "manifest.csv")
        if not os.path.isfile(manifest_csv):
            raise FileNotFoundError(
                f"manifest.csv not found: {manifest_csv}\n"
                f"  (under resolved manifest-root {manifest_root})"
            )

    manifest_index = load_manifest_index(manifest_csv)
    train_scans = load_scan_splits_json(splits_json, "train")
    val_scans = load_scan_splits_json(
        splits_json,
        args.val_split if args.val_split in ("val", "test") else "val",
    )

    img_size = data_config["input_size"][-1]
    g_mean, g_std = _gray_norm_from_data_config(data_config)
    train_tf = VolumeTransform(
        img_size=img_size,
        mean=g_mean,
        std=g_std,
        channels=1,
        is_training=True,
        hflip=0.5,
        scale=(0.8, 1.0),
        crop_pct=args.crop_pct,
    )
    val_tf = VolumeTransform(
        img_size=img_size,
        mean=g_mean,
        std=g_std,
        channels=1,
        is_training=False,
        crop_pct=args.crop_pct,
    )

    clinical_map = getattr(args, "class_map", None)
    if not isinstance(clinical_map, dict):
        order = ["CN", "EMCI", "MCI", "LMCI", "AD"]
        n = int(args.num_classes or 3)
        clinical_map = {order[i]: i for i in range(n) if i < len(order)}

    ds_kw = dict(
        manifest_root=manifest_root,
        manifest_index=manifest_index,
        view_names=view_names,
        view_dir_map=view_dir_map,
        slice_indices=slice_idx,
        tissues=tissues,
    )
    dataset_train = ManifestTriViewDataset(
        rel_path_scans=train_scans,
        class_to_idx=clinical_map,
        transform=train_tf,
        **ds_kw,
    )
    dataset_eval = ManifestTriViewDataset(
        rel_path_scans=val_scans,
        class_to_idx=dataset_train.class_to_idx,
        transform=val_tf,
        **ds_kw,
    )

    if logger:
        logger.info(
            "HTFV manifest (separate tissues): root=%s  splits=%s  views=%s  "
            "anatomy_slices=%s  tissues=%s  => %d images/branch  "
            "train_scans=%d  val_scans=%d  classes=%s",
            manifest_root,
            splits_json,
            view_names,
            ",".join(f"{i:02d}" for i in slice_idx),
            ",".join(tissues),
            images_per_view,
            len(dataset_train),
            len(dataset_eval),
            dataset_train.classes,
        )

    train_sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset_train)
        if args.distributed
        else None
    )
    val_sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset_eval, shuffle=False)
        if args.distributed
        else None
    )

    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    loader_eval = DataLoader(
        dataset_eval,
        batch_size=args.validation_batch_size or args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )
    return loader_train, loader_eval, dataset_train, dataset_eval
