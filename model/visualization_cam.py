#!/usr/bin/env python3
"""Validate MambaVision, export misclassified cases, and Grad-CAM for error analysis."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from timm.data import create_dataset, create_loader, resolve_data_config
from timm.models import create_model, load_checkpoint

from models.mamba2vision import *  # noqa: F401,F403 - registers local MambaVision models

try:
    import yaml
except ImportError:
    yaml = None

try:
    import sklearn  # noqa: F401 — used only to detect sklearn for CM plot

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


_logger = logging.getLogger("visualization_cam")
CLASS_NAMES = ("CN", "MCI", "AD")
DEFAULT_CLASS_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_map.txt")
CLINICAL_LABELS = ("CN", "MCI", "AD")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate checkpoint, per-slice analysis, misclassified export, Grad-CAM."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="",
        help="Training output dir with args.yaml + model_best.pth.tar (fills data-dir, checkpoint, model, ...).",
    )
    parser.add_argument(
        "--args-yaml",
        type=str,
        default="",
        help="Train args.yaml (used with --run-dir or alone to fill hyperparams).",
    )
    parser.add_argument("--data-dir", default="", help="ImageFolder root (legacy), e.g. .../training_3class_axial")
    parser.add_argument(
        "--preprocess-root", default="",
        help="Train-from-raw root (vd. ./adni1/preprocess). Cần --scan-splits-json.",
    )
    parser.add_argument(
        "--scan-splits-json", default="",
        help="JSON train/val/test rel_path_scan (vd. scan_splits_70_15_15.json).",
    )
    parser.add_argument(
        "--preprocess-view", default="axial",
        help="View folder under raw/<scan>/ (axial, oblique_coronal, sagittal, ...).",
    )
    parser.add_argument(
        "--preprocess-tissue", default="rgb",
        choices=["rgb", "gm", "wm", "csf", "overlay"],
        help="PNG suffix: rgb=00.png, gm=00_gm.png, overlay=rgb×gm.",
    )
    parser.add_argument(
        "--preprocessing-log", default="",
        help="CSV log (default: {preprocess-root}/preprocessing_log.csv).",
    )
    parser.add_argument(
        "--class", dest="clinical_class", type=int, default=3, choices=[2, 3, 4, 5],
        help="5=CN/EMCI/MCI/LMCI/AD; 3=CN/MCI/AD; 4=CN/EMCI/LMCI/AD; 2=binary (--binary-task).",
    )
    parser.add_argument(
        "--binary-task", dest="binary_task", default="",
        choices=["", "cn_mci", "cn_ad", "mci_ad"],
        help="Binary 2-class: cn_mci, cn_ad, mci_ad. Label CSV 1-1, không gộp EMCI/LMCI.",
    )
    parser.add_argument("--checkpoint", default="", help="Checkpoint path (.pth / .pth.tar)")
    parser.add_argument("--model", default="mamba2vision_T2", help="Model name")
    parser.add_argument("--num-classes", type=int, default=None, help="Classes (default: from dataset)")
    parser.add_argument("--input-size", default=(3, 224, 224), nargs=3, type=int, metavar=("C", "H", "W"))
    parser.add_argument("--crop-pct", type=float, default=1.0, help="Validation crop percent")
    parser.add_argument("--interpolation", default="", help="Image resize interpolation")
    parser.add_argument("--mean", nargs="+", type=float, default=None)
    parser.add_argument("--std", nargs="+", type=float, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Eval splits under data-dir (default: val test when --run-dir, else val).",
    )
    parser.add_argument("--split", default="", help="Deprecated: single split; use --splits")
    parser.add_argument("--class-map", default="", help="timm class map; empty = ImageFolder class folders")
    parser.add_argument("--batch-size", type=int, default=72)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true", help="Use torch autocast")
    parser.add_argument("--seed", type=int, default=42, help="Seed for CAM sample selection")
    parser.add_argument("--target-layer", default="norm", help="Grad-CAM layer (default: norm)")
    parser.add_argument(
        "--cam-fallback-split",
        default="train",
        help="Split for Grad-CAM if a class is missing from --split (empty to disable)",
    )
    parser.add_argument("--out-dir", default="", help="Output directory (default: <run-dir>/eval_analysis)")
    parser.add_argument("--results-csv", default="val_results.csv", help="Per-image CSV basename per split")
    parser.add_argument("--cam-file", default="gradcam_one_per_class.png", help="1 sample/class overview")
    parser.add_argument(
        "--cam-mode",
        choices=("overview", "misclassified", "both", "none"),
        default="none",
        help="Grad-CAM heatmaps. 'overview'=1 sample/class; 'misclassified'=errors; 'both'=all.",
    )
    parser.add_argument(
        "--cam-only",
        action="store_true",
        help="Skip eval loop; reuse existing <split>_results.csv in --out-dir and run Grad-CAM only.",
    )
    parser.add_argument(
        "--cam-split",
        default="val",
        help="Split used for Grad-CAM sample selection (default: val).",
    )
    parser.add_argument(
        "--max-overview-per-class",
        type=int,
        default=3,
        help="Correctly classified samples per class in overview Grad-CAM grid.",
    )
    parser.add_argument(
        "--max-misclassified-cam",
        type=int,
        default=36,
        help="Max misclassified images to render Grad-CAM for (sorted by confidence of wrong pred)",
    )
    parser.add_argument(
        "--max-per-error-pair",
        type=int,
        default=4,
        help="Max CAM images per (true_class, pred_class) pair",
    )
    parser.add_argument(
        "--copy-misclassified",
        action="store_true",
        default=True,
        help="Copy misclassified PNGs into out-dir/misclassified/ with annotation (default: on)",
    )
    parser.add_argument(
        "--no-copy-misclassified",
        action="store_false",
        dest="copy_misclassified",
        help="Skip copying misclassified images",
    )
    return parser.parse_args()


def resolve_path(path: str, *bases: str) -> str:
    if not path:
        return path
    if os.path.isabs(path) and os.path.exists(path):
        return os.path.abspath(path)
    for base in bases:
        if not base:
            continue
        cand = os.path.normpath(os.path.join(base, path))
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(path)


def load_train_args_yaml(yaml_path: str) -> dict:
    if yaml is None:
        raise RuntimeError("PyYAML required: pip install pyyaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def find_checkpoint_in_run_dir(run_dir: str) -> str:
    run_dir = os.path.abspath(run_dir)
    names = (
        "model_best.pth.tar",
        "model_best.pth",
        "best.pth.tar",
        "checkpoint-best.pth.tar",
        "last.pth.tar",
    )
    for name in names:
        p = os.path.join(run_dir, name)
        if os.path.isfile(p):
            return p
    for fn in sorted(os.listdir(run_dir)):
        if fn.startswith("checkpoint-") and fn.endswith(".pth.tar"):
            return os.path.join(run_dir, fn)
    raise FileNotFoundError(f"No checkpoint in {run_dir}")


def apply_train_config_to_args(args):
    """Merge args.yaml + run-dir into CLI args."""
    yaml_path = args.args_yaml
    run_dir = args.run_dir
    if run_dir and not yaml_path:
        yaml_path = os.path.join(run_dir, "args.yaml")
    train_cfg = {}
    if yaml_path and os.path.isfile(yaml_path):
        train_cfg = load_train_args_yaml(yaml_path)
        _logger.info("Loaded train config: %s", yaml_path)

    if run_dir:
        run_dir = os.path.abspath(run_dir)
        if not args.checkpoint:
            args.checkpoint = find_checkpoint_in_run_dir(run_dir)
        if not args.out_dir:
            args.out_dir = os.path.join(run_dir, "eval_analysis")

    if train_cfg:
        if not args.data_dir and train_cfg.get("data_dir"):
            args.data_dir = train_cfg["data_dir"]
        if train_cfg.get("model"):
            args.model = train_cfg["model"]
        if args.num_classes is None and train_cfg.get("num_classes") is not None:
            args.num_classes = int(train_cfg["num_classes"])
        if train_cfg.get("input_size"):
            args.input_size = tuple(int(x) for x in train_cfg["input_size"])
        if train_cfg.get("crop_pct") is not None:
            args.crop_pct = float(train_cfg["crop_pct"])
        if train_cfg.get("interpolation"):
            args.interpolation = train_cfg["interpolation"]
        if train_cfg.get("mean"):
            args.mean = train_cfg["mean"]
        if train_cfg.get("std"):
            args.std = train_cfg["std"]
        if train_cfg.get("batch_size"):
            args.batch_size = int(train_cfg.get("validation_batch_size") or train_cfg["batch_size"])
        if train_cfg.get("workers") is not None:
            args.workers = int(train_cfg["workers"])
        if train_cfg.get("class_map"):
            args.class_map = train_cfg["class_map"]
        if train_cfg.get("amp") and not args.amp:
            args.amp = bool(train_cfg["amp"])
        if not args.preprocess_root and train_cfg.get("preprocess_root"):
            args.preprocess_root = train_cfg["preprocess_root"]
        if not args.scan_splits_json and train_cfg.get("scan_splits_json"):
            args.scan_splits_json = train_cfg["scan_splits_json"]
        if train_cfg.get("preprocess_view"):
            args.preprocess_view = train_cfg["preprocess_view"]
        if train_cfg.get("preprocess_tissue"):
            args.preprocess_tissue = train_cfg["preprocess_tissue"]
        if train_cfg.get("preprocessing_log"):
            args.preprocessing_log = train_cfg["preprocessing_log"]
        if train_cfg.get("clinical_class") is not None:
            args.clinical_class = int(train_cfg["clinical_class"])
        if train_cfg.get("binary_task") and not (getattr(args, "binary_task", "") or "").strip():
            args.binary_task = str(train_cfg["binary_task"])

    use_preprocess = bool(getattr(args, "preprocess_root", ""))
    if use_preprocess:
        args.preprocess_root = resolve_path(
            args.preprocess_root,
            os.getcwd(),
            REPO_ROOT,
            os.path.dirname(args.run_dir) if args.run_dir else "",
        )
        if not os.path.isdir(args.preprocess_root):
            raise FileNotFoundError(f"preprocess-root not found: {args.preprocess_root}")
        if not args.scan_splits_json:
            raise ValueError("--preprocess-root requires --scan-splits-json (or args.yaml)")
        args.scan_splits_json = resolve_path(
            args.scan_splits_json,
            os.getcwd(),
            REPO_ROOT,
            args.preprocess_root,
            os.path.dirname(args.run_dir) if args.run_dir else "",
        )
        if not os.path.isfile(args.scan_splits_json):
            raise FileNotFoundError(f"scan-splits-json not found: {args.scan_splits_json}")
        _apply_clinical_config(args)
    elif not args.data_dir:
        raise ValueError(
            "Set --preprocess-root + --scan-splits-json, or --data-dir, "
            "or --run-dir with args.yaml"
        )
    else:
        args.data_dir = resolve_path(
            args.data_dir,
            os.getcwd(),
            REPO_ROOT,
            os.path.join(REPO_ROOT, "mamba2vision"),
            os.path.dirname(args.run_dir) if args.run_dir else "",
        )
        if not os.path.isdir(args.data_dir):
            raise FileNotFoundError(f"data-dir not found: {args.data_dir}")
    if not args.checkpoint:
        raise ValueError("Set --checkpoint or --run-dir")
    args.checkpoint = resolve_path(
        args.checkpoint,
        args.run_dir or os.getcwd(),
        REPO_ROOT,
    )
    if not args.out_dir:
        args.out_dir = os.path.join(os.getcwd(), "eval_analysis")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.splits is None:
        args.splits = ["val", "test"] if args.run_dir else ([args.split] if args.split else ["val"])
    elif args.split and args.split not in args.splits:
        args.splits = list(args.splits) + [args.split]

    return args


def is_clinical_3class(class_names) -> bool:
    if not class_names or len(class_names) != 3:
        return False
    return {(n or "").upper().strip() for n in class_names} == {"CN", "MCI", "AD"}


def parse_scan_slice_from_basename(basename: str) -> tuple[str, int | None]:
    """Legacy ImageFolder: 'scan_prefix_07.png' -> (scan_key, 7)."""
    m = re.match(r"^(.*)_(\d{2})\.png$", basename, flags=re.IGNORECASE)
    if m:
        return m.group(1), int(m.group(2))
    return os.path.splitext(basename)[0], None


def parse_scan_slice_from_path(sample_path: str) -> tuple[str, int | None]:
    """Preprocess raw: .../raw/<scan>/axial/03_gm.png -> (<scan>, 3)."""
    basename = os.path.basename(sample_path or "")
    m = re.match(r"^(\d{2})(?:_[a-z]+)?\.png$", basename, flags=re.IGNORECASE)
    if m:
        slice_idx = int(m.group(1))
        view_dir = os.path.dirname(sample_path)
        scan_key = os.path.basename(os.path.dirname(view_dir))
        return scan_key, slice_idx
    return parse_scan_slice_from_basename(basename)


def _apply_clinical_config(args) -> None:
    """class_map / num_classes — cùng thứ tự ưu tiên như train.py (preprocess)."""
    split_path = (getattr(args, "scan_splits_json", "") or "").strip()
    if split_path and os.path.isfile(split_path):
        from utils.preprocess_slice_dataset import load_scan_splits_meta
        meta = load_scan_splits_meta(os.path.abspath(split_path))
        if meta.get("class_map"):
            args.class_map = meta["class_map"]
            if args.num_classes is None:
                args.num_classes = meta.get("num_classes") or len(set(meta["class_map"].values()))
            if meta.get("binary_task") and not (getattr(args, "binary_task", "") or "").strip():
                args.binary_task = meta["binary_task"]
            return
    binary_task = (getattr(args, "binary_task", "") or "").strip()
    if binary_task:
        from utils.preprocess_slice_dataset import resolve_clinical_config
        cfg = resolve_clinical_config(binary_task=binary_task)
        args.class_map = cfg["class_map"]
        if args.num_classes is None:
            args.num_classes = cfg["num_classes"]
        return
    cm = getattr(args, "class_map", None)
    if isinstance(cm, str) and cm.strip() and os.path.isfile(cm.strip()):
        cm_path = resolve_path(cm.strip(), os.getcwd(), REPO_ROOT, os.path.dirname(__file__))
        with open(cm_path, encoding="utf-8") as f:
            labels = [ln.strip() for ln in f if ln.strip()]
        args.class_map = {name: i for i, name in enumerate(labels)}
        if args.num_classes is None:
            args.num_classes = len(labels)
        return
    n_clinical = int(getattr(args, "clinical_class", 3) or 3)
    from utils.preprocess_slice_dataset import resolve_clinical_config
    cfg = resolve_clinical_config(num_classes=n_clinical, binary_task=binary_task)
    args.class_map = cfg["class_map"]
    if args.num_classes is None:
        args.num_classes = cfg["num_classes"]


def resolve_class_to_idx(args) -> dict[str, int]:
    cm = getattr(args, "class_map", None)
    if isinstance(cm, dict):
        return dict(cm)
    cm_path = (cm or "").strip() if isinstance(cm, str) else ""
    if cm_path and os.path.isfile(cm_path):
        cm_path = resolve_path(cm_path, os.getcwd(), REPO_ROOT, os.path.dirname(__file__))
        with open(cm_path, encoding="utf-8") as f:
            labels = [ln.strip() for ln in f if ln.strip()]
        return {name: i for i, name in enumerate(labels)}
    from utils.preprocess_slice_dataset import resolve_clinical_config
    n = int(getattr(args, "clinical_class", 3) or getattr(args, "num_classes", 3) or 3)
    binary_task = (getattr(args, "binary_task", "") or "").strip()
    return dict(resolve_clinical_config(num_classes=n, binary_task=binary_task)["class_map"])


def display_class_names(args, dataset, num_classes=None) -> list[str]:
    """Tên class cho confusion matrix (2-class dùng clinical_classes từ split JSON)."""
    split_path = (getattr(args, "scan_splits_json", "") or "").strip()
    if split_path and os.path.isfile(split_path):
        from utils.preprocess_slice_dataset import load_scan_splits_meta
        meta = load_scan_splits_meta(os.path.abspath(split_path))
        if meta.get("clinical_classes"):
            return list(meta["clinical_classes"])
    cm = getattr(args, "class_map", None)
    if isinstance(cm, dict) and num_classes:
        idx_to_name: dict[int, str] = {}
        for name, idx in cm.items():
            if idx not in idx_to_name:
                idx_to_name[idx] = str(name)
        if len(idx_to_name) == num_classes:
            return [idx_to_name[i] for i in range(num_classes)]
    return ordered_class_names(dataset, num_classes)


def accuracy_topk(logits, target, topk=(1, 2)):
    maxk = max(topk)
    _, pred = logits.topk(maxk, dim=1)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    return [correct[:k].reshape(-1).float().sum(0).mul_(100.0 / target.numel()) for k in topk]


def ordered_class_names(dataset, num_classes=None):
    if hasattr(dataset, "classes"):
        return list(dataset.classes)
    class_to_idx = getattr(getattr(dataset, "reader", None), "class_to_idx", None)
    if class_to_idx:
        return [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    if num_classes is not None:
        return [f"class_{i}" for i in range(num_classes)]
    return list(CLASS_NAMES)


def dataset_samples(dataset):
    reader = getattr(dataset, "reader", None)
    if reader is not None and hasattr(reader, "samples"):
        return list(reader.samples)
    if hasattr(dataset, "samples"):
        return list(dataset.samples)
    raise RuntimeError("Cannot access dataset samples for Grad-CAM selection.")


def parse_class_folder(name: str) -> dict[str, str]:
    """'5-coronal-MCI' -> {view: coronal, clinical: MCI, raw: ...}."""
    raw = (name or "").strip()
    body = re.sub(r"^\d+-", "", raw)
    parts = body.rsplit("-", 1)
    if len(parts) == 2:
        view, clinical = parts[0].lower(), parts[1].upper()
        if view in ("sagittalad",):
            view = "sagittal"
        return {"view": view, "clinical": clinical, "raw": raw}
    return {"view": "unknown", "clinical": raw.upper(), "raw": raw}


def _make_short_label(name: str) -> str:
    info = parse_class_folder(name)
    view_map = {
        "axial": "Axial",
        "coronal-30": "Cor30",
        "coronal": "Cor",
        "sagittal": "Sag",
        "sagittalad": "Sag",
        "unknown": "?",
    }
    v = view_map.get(info["view"], info["view"][:5])
    return f"{v}\n{info['clinical']}"


def build_model(args, device, num_classes):
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=num_classes,
        in_chans=args.input_size[0],
    )
    load_checkpoint(model, args.checkpoint, use_ema=False)
    model.to(device)
    model.eval()
    return model


def build_preprocess_dataset_and_loader(args, data_config, device, split: str):
    from torch.utils.data import DataLoader
    from utils.preprocess_slice_dataset import (
        PREPROCESS_VIEW_DIRS,
        PreprocessSliceDataset,
        load_preprocessing_logs_for_roots,
        load_scan_splits_json,
        load_scan_splits_meta,
        normalize_preprocess_tissue,
        resolve_preprocess_roots,
    )
    from utils.triview_dataset import build_triview_transform

    split_meta = load_scan_splits_meta(args.scan_splits_json)
    roots = resolve_preprocess_roots(args.preprocess_root, split_meta)
    splits = load_scan_splits_json(args.scan_splits_json)
    if split not in splits or not splits[split]:
        raise FileNotFoundError(
            f"Split {split!r} missing or empty in {args.scan_splits_json}"
        )
    manifest_index = load_preprocessing_logs_for_roots(roots)

    view_key = (getattr(args, "preprocess_view", "") or "axial").strip()
    if view_key not in PREPROCESS_VIEW_DIRS:
        raise ValueError(f"Unknown --preprocess-view {view_key!r}")
    view_subdir = PREPROCESS_VIEW_DIRS[view_key]
    tissue = normalize_preprocess_tissue(getattr(args, "preprocess_tissue", "rgb"))
    class_to_idx = resolve_class_to_idx(args)
    clinical_classes = split_meta.get("clinical_classes")

    img_size = data_config["input_size"][-1]
    crop_pct = float(getattr(args, "crop_pct", None) or data_config.get("crop_pct") or 1.0)
    transform = build_triview_transform(
        False, img_size, data_config["mean"], data_config["std"], crop_pct,
    )
    dataset = PreprocessSliceDataset(
        preprocess_roots=roots,
        rel_path_scans=splits[split],
        manifest_index=manifest_index,
        view_subdir=view_subdir,
        class_to_idx=class_to_idx,
        clinical_classes=clinical_classes,
        transform=transform,
        tissue=tissue,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            f"No PNGs for split={split} view={view_subdir} tissue={tissue} under {list(roots.values())}"
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    return dataset, loader


def build_dataset_and_loader(args, data_config, device, split: str):
    if getattr(args, "preprocess_root", ""):
        return build_preprocess_dataset_and_loader(args, data_config, device, split)
    class_map = args.class_map or None
    dataset = create_dataset(
        "",
        root=args.data_dir,
        split=split,
        is_training=False,
        class_map=class_map,
        batch_size=args.batch_size,
    )
    loader = create_loader(
        dataset,
        input_size=data_config["input_size"],
        batch_size=args.batch_size,
        is_training=False,
        use_prefetcher=False,
        interpolation=data_config["interpolation"],
        mean=data_config["mean"],
        std=data_config["std"],
        num_workers=args.workers,
        crop_pct=data_config["crop_pct"],
        crop_mode=data_config["crop_mode"],
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    return dataset, loader


def validate(model, loader, device, amp_context, class_names, sample_paths, results_path):
    criterion = nn.CrossEntropyLoss().to(device)
    n = len(class_names)
    total = 0
    loss_sum = 0.0
    top1_sum = 0.0
    top2_sum = 0.0
    confusion = np.zeros((n, n), dtype=np.int64)
    rows = []

    with torch.no_grad():
        sample_offset = 0
        for batch_idx, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with amp_context():
                logits = model(images)
                loss = criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)
            acc1, acc2 = accuracy_topk(logits, targets, topk=(1, 2))
            batch_size = targets.numel()

            total += batch_size
            loss_sum += loss.item() * batch_size
            top1_sum += acc1.item() * batch_size
            top2_sum += acc2.item() * batch_size

            for local_idx, (true_idx, pred_idx, prob_row) in enumerate(
                zip(targets.cpu().tolist(), pred.cpu().tolist(), probs.cpu().tolist())
            ):
                sample_path = sample_paths[sample_offset + local_idx] if sample_paths else ""
                basename = os.path.basename(sample_path)
                scan_key, slice_idx = parse_scan_slice_from_path(sample_path)
                true_name = class_names[true_idx]
                pred_name = class_names[pred_idx]
                true_meta = parse_class_folder(true_name)
                pred_meta = parse_class_folder(pred_name)
                top3 = sorted(enumerate(prob_row), key=lambda x: -x[1])[:3]

                confusion[true_idx, pred_idx] += 1
                row = {
                    "batch": batch_idx,
                    "path": sample_path,
                    "basename": basename,
                    "scan_key": scan_key,
                    "slice_idx": slice_idx if slice_idx is not None else "",
                    "true": true_name,
                    "pred": pred_name,
                    "correct": int(true_idx == pred_idx),
                    "pred_prob": prob_row[pred_idx],
                    "true_prob": prob_row[true_idx],
                    "true_view": true_meta["view"],
                    "pred_view": pred_meta["view"],
                    "true_clinical": true_meta["clinical"],
                    "pred_clinical": pred_meta["clinical"],
                    "clinical_correct": int(true_meta["clinical"] == pred_meta["clinical"]),
                    "view_correct": int(true_meta["view"] == pred_meta["view"]),
                    "top1_pred": class_names[top3[0][0]],
                    "top1_prob": top3[0][1],
                }
                if len(top3) > 1:
                    row["top2_pred"] = class_names[top3[1][0]]
                    row["top2_prob"] = top3[1][1]
                if len(top3) > 2:
                    row["top3_pred"] = class_names[top3[2][0]]
                    row["top3_prob"] = top3[2][1]
                for i, name in enumerate(class_names):
                    row[f"prob_{name}"] = prob_row[i]
                rows.append(row)
            sample_offset += batch_size

    if results_path and rows:
        with open(results_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    metrics = {
        "loss": loss_sum / max(total, 1),
        "acc1": top1_sum / max(total, 1),
        "acc2": top2_sum / max(total, 1),
        "confusion": confusion,
        "total": total,
        "rows": rows,
    }
    return metrics


def format_cm_axis_labels(class_names):
    if is_clinical_3class(class_names):
        return list(class_names)
    return [_make_short_label(c) if len(c) > 8 else c for c in class_names]


def plot_confusion_matrix(cm, class_names, save_path, title_suffix=""):
    if not HAS_SKLEARN:
        _logger.warning("sklearn not installed; skipping confusion matrix plot.")
        return
    n = len(class_names)
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    cm_pct = 100.0 * cm.astype(np.float64) / row_sums
    short_labels = format_cm_axis_labels(class_names)
    cls_title = "3-Class CN/MCI/AD" if is_clinical_3class(class_names) else (
        "9-Class View×Label" if n == 9 else f"{n}-Class"
    )

    fig, ax = plt.subplots(figsize=(max(8, n * 1.4), max(7, n * 1.1)), dpi=160)
    im = ax.imshow(cm_pct, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(short_labels, fontsize=9 if n <= 3 else 8)
    ax.set_yticklabels(short_labels, fontsize=9 if n <= 3 else 8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(n):
        row_sum = max(int(cm[i].sum()), 1)
        for j in range(n):
            cnt = int(cm[i, j])
            pct = 100.0 * cnt / row_sum
            txt = f"{cnt}\n({pct:.0f}%)" if cnt else "0"
            ax.text(
                j, i, txt, ha="center", va="center",
                color="white" if cm_pct[i, j] > 50 else "black",
                fontsize=8 if n <= 3 else 6,
            )
    ax.set_title(f"Confusion matrix — {cls_title} {title_suffix}", fontsize=12, pad=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label("Row % (true class)", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _logger.info("Saved confusion matrix: %s", save_path)


def analyze_slice_accuracy(rows, class_names, out_dir, split_name):
    """Per png_index (00–09) accuracy, sorted high → low."""
    by_slice = defaultdict(lambda: {"total": 0, "correct": 0, "by_true": defaultdict(lambda: {"n": 0, "ok": 0})})
    for r in rows:
        si = r.get("slice_idx")
        if si == "" or si is None:
            continue
        si = int(si)
        by_slice[si]["total"] += 1
        by_slice[si]["correct"] += int(r["correct"])
        t = r.get("true_clinical") or r["true"]
        by_slice[si]["by_true"][t]["n"] += 1
        by_slice[si]["by_true"][t]["ok"] += int(r["correct"])

    stats = []
    for si in sorted(by_slice.keys()):
        d = by_slice[si]
        acc = 100.0 * d["correct"] / max(d["total"], 1)
        per_cls = {c: round(100.0 * v["ok"] / max(v["n"], 1), 2) for c, v in sorted(d["by_true"].items())}
        stats.append({
            "split": split_name,
            "slice_idx": si,
            "png_file": f"{si:02d}.png",
            "total": d["total"],
            "correct": d["correct"],
            "acc_pct": round(acc, 2),
            **{f"acc_{c}": per_cls.get(c, 0.0) for c in class_names},
        })
    stats.sort(key=lambda x: (-x["acc_pct"], x["slice_idx"]))

    csv_path = os.path.join(out_dir, f"slice_accuracy_{split_name}.csv")
    if stats:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
            writer.writeheader()
            writer.writerows(stats)

        ordered = sorted(stats, key=lambda x: x["slice_idx"])
        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
        xs = [s["slice_idx"] for s in ordered]
        ys = [s["acc_pct"] for s in ordered]
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(xs)))
        bars = ax.bar([f"{x:02d}" for x in xs], ys, color=colors)
        overall = 100.0 * sum(r["correct"] for r in rows) / max(len(rows), 1)
        ax.axhline(overall, color="red", ls="--", lw=1, label=f"Overall {overall:.1f}%")
        ax.set_xlabel("Slice png_index (00–09)")
        ax.set_ylabel("Accuracy %")
        ax.set_title(f"Per-slice accuracy ({split_name})")
        ax.set_ylim(0, 100)
        for bar, y in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, y + 1, f"{y:.1f}", ha="center", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"slice_accuracy_{split_name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        _logger.info(
            "Slice ranking (%s): %s",
            split_name,
            ", ".join(f"{s['png_file']}={s['acc_pct']:.1f}%" for s in stats),
        )
    return stats


def analyze_subject_majority_vote(rows, class_names, out_dir, split_name):
    """Group 10 slices / scan → majority vote."""
    by_scan = defaultdict(list)
    for r in rows:
        if r.get("scan_key"):
            by_scan[r["scan_key"]].append(r)

    subj_rows = []
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for scan_key, parts in sorted(by_scan.items()):
        true_name = parts[0]["true"]
        true_idx = class_names.index(true_name)
        votes = Counter(p["pred"] for p in parts)
        pred_name = votes.most_common(1)[0][0]
        pred_idx = class_names.index(pred_name)
        subj_rows.append({
            "scan_key": scan_key,
            "true": true_name,
            "pred": pred_name,
            "correct": int(true_name == pred_name),
            "n_slices": len(parts),
            "slice_acc_pct": round(100.0 * sum(int(p["correct"]) for p in parts) / max(len(parts), 1), 2),
            "vote_counts": dict(votes),
        })
        confusion[true_idx, pred_idx] += 1

    n = len(subj_rows)
    ok = sum(r["correct"] for r in subj_rows)
    acc = 100.0 * ok / max(n, 1)
    if subj_rows:
        flat = []
        for r in subj_rows:
            row = {k: v for k, v in r.items() if k != "vote_counts"}
            for c in class_names:
                row[f"votes_{c}"] = r["vote_counts"].get(c, 0)
            flat.append(row)
        with open(os.path.join(out_dir, f"subject_majority_{split_name}.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            writer.writeheader()
            writer.writerows(flat)
    plot_confusion_matrix(
        confusion, class_names,
        os.path.join(out_dir, f"confusion_matrix_subject_majority_{split_name}.png"),
        title_suffix=f"({split_name} subject vote)",
    )
    _logger.info(
        "Subject majority (%s): %d scans acc=%.2f%% | slice-level=%.2f%%",
        split_name, n, acc,
        100.0 * sum(r["correct"] for r in rows) / max(len(rows), 1),
    )
    return {"acc_pct": acc, "n_subjects": n, "rows": subj_rows}


def write_improvement_notes(out_dir, slice_stats_val, slice_stats_test, summary_val, summary_test):
    md_path = os.path.join(out_dir, "diagnosis_and_next_steps.md")
    best_val = slice_stats_val[:3] if slice_stats_val else []
    worst_val = list(reversed(slice_stats_val[-3:])) if slice_stats_val else []
    lines = [
        "# Model diagnosis (axial 10-slice, 3-class)",
        "",
        f"- Val slice-level acc: **{summary_val.get('acc_9class_pct', 0):.2f}%**",
        f"- Val subject majority acc: **{summary_val.get('subject_majority_acc_pct', 0):.2f}%**",
    ]
    if summary_test:
        lines.append(f"- Test slice-level acc: **{summary_test.get('acc_9class_pct', 0):.2f}%**")
        lines.append(f"- Test subject majority acc: **{summary_test.get('subject_majority_acc_pct', 0):.2f}%**")
    lines.extend(["", "## Best / worst axial slices (val)", ""])
    if best_val:
        lines.append("Best: " + ", ".join(f"`{s['png_file']}` {s['acc_pct']:.1f}%" for s in best_val))
    if worst_val:
        lines.append("Worst: " + ", ".join(f"`{s['png_file']}` {s['acc_pct']:.1f}%" for s in worst_val))
    lines.extend([
        "",
        "## Why ~50% vs 70% target",
        "",
        "1. Each PNG is one slice — 10× samples/scan but weak individual signal.",
        "2. MCI↔CN overlap on hippocampal atrophy.",
        "3. Single axial view only.",
        "4. Check per-class recall in error_summary.json.",
        "",
        "## Next steps",
        "",
        "- Retrain on top slices from slice_accuracy_val.csv (e.g. `--slices 4 5 6 7 8`).",
        "- Subject-level: average logits over 10 slices at eval/train.",
        "- Try `--focal-gamma 2 --class-weight disease` in train.py.",
        "- Compare sagittal single-view.",
        "- Run with `--cam-mode misclassified` for Grad-CAM on errors.",
        "",
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    _logger.info("Wrote %s", md_path)


def analyze_errors(rows, class_names, out_dir, split_name=""):
    """Write JSON + markdown report: view vs clinical confusion."""
    n_wrong = sum(1 for r in rows if not r["correct"])
    n_total = len(rows)
    clinical_correct = sum(1 for r in rows if r["clinical_correct"])
    view_correct = sum(1 for r in rows if r["view_correct"])

    pair_9 = Counter((r["true"], r["pred"]) for r in rows if not r["correct"])
    pair_clinical = Counter(
        (r["true_clinical"], r["pred_clinical"]) for r in rows if not r["clinical_correct"]
    )

    by_true = defaultdict(lambda: {"total": 0, "correct": 0, "confusions": Counter()})
    for r in rows:
        t = r["true"]
        by_true[t]["total"] += 1
        if r["correct"]:
            by_true[t]["correct"] += 1
        else:
            by_true[t]["confusions"][r["pred"]] += 1

    by_view = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in rows:
        v = r["true_view"]
        by_view[v]["total"] += 1
        if r["correct"]:
            by_view[v]["correct"] += 1

    by_clinical = defaultdict(lambda: {"total": 0, "clinical_ok": 0})
    for r in rows:
        c = r["true_clinical"]
        by_clinical[c]["total"] += 1
        if r["clinical_correct"]:
            by_clinical[c]["clinical_ok"] += 1

    summary = {
        "total_images": n_total,
        "wrong_9class": n_wrong,
        "acc_9class_pct": round(100.0 * (n_total - n_wrong) / max(n_total, 1), 2),
        "acc_clinical_pct": round(100.0 * clinical_correct / max(n_total, 1), 2),
        "acc_view_match_pct": round(100.0 * view_correct / max(n_total, 1), 2),
        "top_confusions_9class": [
            {"true": t, "pred": p, "count": c}
            for (t, p), c in pair_9.most_common(20)
        ],
        "top_confusions_clinical": [
            {"true": t, "pred": p, "count": c}
            for (t, p), c in pair_clinical.most_common(10)
        ],
        "per_class": {
            name: {
                "acc_pct": round(100.0 * d["correct"] / max(d["total"], 1), 2),
                "total": d["total"],
                "top_wrong_preds": dict(d["confusions"].most_common(5)),
            }
            for name, d in sorted(by_true.items())
        },
        "per_view": {
            v: {
                "acc_pct": round(100.0 * d["correct"] / max(d["total"], 1), 2),
                "total": d["total"],
            }
            for v, d in sorted(by_view.items())
        },
        "per_clinical": {
            c: {
                "clinical_acc_pct": round(100.0 * d["clinical_ok"] / max(d["total"], 1), 2),
                "total": d["total"],
            }
            for c, d in sorted(by_clinical.items())
        },
    }

    json_path = os.path.join(out_dir, f"error_summary_{split_name}.json" if split_name else "error_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(out_dir, f"error_report_{split_name}.md" if split_name else "error_report.md")
    lines = [
        "# Error analysis report",
        "",
        f"- Images: **{n_total}** | 9-class wrong: **{n_wrong}** | Acc@9: **{summary['acc_9class_pct']:.2f}%**",
        f"- Clinical label (CN/MCI/AD) acc: **{summary['acc_clinical_pct']:.2f}%**",
        f"- Same view type predicted: **{summary['acc_view_match_pct']:.2f}%** (only meaningful for 9-class folders)",
        "",
        "## Top wrong pairs (9-class folder)",
        "",
        "| True | Predicted | Count |",
        "|------|-----------|-------|",
    ]
    for item in summary["top_confusions_9class"][:15]:
        lines.append(f"| {item['true']} | {item['pred']} | {item['count']} |")
    lines.extend([
        "",
        "## Top wrong pairs (clinical CN/MCI/AD only)",
        "",
        "| True | Predicted | Count |",
        "|------|-----------|-------|",
    ])
    for item in summary["top_confusions_clinical"][:10]:
        lines.append(f"| {item['true']} | {item['pred']} | {item['count']} |")
    lines.extend(["", "## Per 9-class folder", ""])
    for name in class_names:
        pc = summary["per_class"].get(name, {})
        if not pc:
            continue
        wrong = ", ".join(f"{p}({n})" for p, n in pc.get("top_wrong_preds", {}).items()) or "—"
        lines.append(f"- **{name}**: {pc.get('acc_pct', 0):.1f}% ({pc.get('total', 0)} img) — wrong→ {wrong}")
    lines.extend(["", "## Per view (from folder name)", ""])
    for v, pv in summary["per_view"].items():
        lines.append(f"- **{v}**: {pv['acc_pct']:.1f}% ({pv['total']} img)")
    lines.extend(["", "## Per clinical label", ""])
    for c, pc in summary["per_clinical"].items():
        lines.append(f"- **{c}**: {pc['clinical_acc_pct']:.1f}% ({pc['total']} img)")
    lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    _logger.info("Saved %s and %s", json_path, md_path)
    return summary


def _annotate_image(path, lines, out_path):
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    y = 4
    for line in lines:
        draw.rectangle([2, y - 2, img.width - 2, y + 16], fill=(0, 0, 0))
        draw.text((6, y), line, fill=(255, 255, 0), font=font)
        y += 18
    img.save(out_path)


def export_misclassified_copies(rows, out_dir):
    base = os.path.join(out_dir, "misclassified")
    os.makedirs(base, exist_ok=True)
    wrong = [r for r in rows if not r["correct"]]
    for r in wrong:
        sub = f"{r['true']}__pred_{r['pred']}"
        dest_dir = os.path.join(base, sub)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, r["basename"])
        if not os.path.isfile(r["path"]):
            continue
        lines = [
            f"T:{r['true']}",
            f"P:{r['pred']} ({r['pred_prob']:.2f})",
            f"clin {r['true_clinical']}->{r['pred_clinical']}",
            f"2nd {r['top2_pred']} ({r['top2_prob']:.2f})",
        ]
        _annotate_image(r["path"], lines, dest)
    _logger.info("Exported %d misclassified images under %s", len(wrong), base)


def select_misclassified_for_cam(rows, class_names, max_total, max_per_pair, seed):
    wrong = [r for r in rows if not r["correct"]]
    by_pair = defaultdict(list)
    for r in wrong:
        by_pair[(r["true"], r["pred"])].append(r)
    for key in by_pair:
        by_pair[key].sort(key=lambda x: -x["pred_prob"])

    rng = random.Random(seed)
    selected = []
    pairs = sorted(by_pair.keys(), key=lambda k: -sum(x["pred_prob"] for x in by_pair[k]))
    for pair in pairs:
        pool = by_pair[pair][:max_per_pair]
        rng.shuffle(pool)
        for r in pool:
            if len(selected) >= max_total:
                return selected
            true_idx = class_names.index(r["true"])
            pred_idx = class_names.index(r["pred"])
            selected.append((r["path"], r["true"], r["pred"], true_idx, pred_idx, r))
    return selected


class GradCam:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, image_tensor, target_idx):
        self.activations = None
        self.gradients = None
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)
        score = logits[:, target_idx].sum()
        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        if self.activations.ndim != 4:
            raise RuntimeError(
                f"Target layer must output NCHW feature maps, got shape {tuple(self.activations.shape)}."
            )

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False,
        )
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), logits.detach()

    def close(self):
        for handle in self.handles:
            handle.remove()


def image_to_tensor(image_path, data_config, device):
    image = Image.open(image_path).convert("RGB")
    width, height = data_config["input_size"][-1], data_config["input_size"][-2]
    display = image.resize((width, height), Image.BICUBIC)
    arr = np.asarray(display).astype(np.float32) / 255.0

    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor(data_config["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(data_config["std"], dtype=torch.float32).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.to(device), arr


def load_results_rows_from_csv(csv_path: str) -> list[dict]:
    rows = []
    int_fields = ("correct", "clinical_correct", "view_correct", "batch", "slice_idx")
    float_fields = ("pred_prob", "true_prob", "top1_prob", "top2_prob", "top3_prob")
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in int_fields:
                if k in r and r[k] != "":
                    r[k] = int(r[k])
            for k in float_fields:
                if k in r and r[k] != "":
                    r[k] = float(r[k])
            rows.append(r)
    return rows


def select_one_sample_per_class(samples, class_names, seed, fallback_samples=None, fallback_name="train"):
    by_class = defaultdict(list)
    for path, target in samples:
        by_class[int(target)].append((path, "val"))

    fallback_by_class = defaultdict(list)
    if fallback_samples:
        for path, target in fallback_samples:
            fallback_by_class[int(target)].append((path, fallback_name))

    rng = random.Random(seed)
    selected = []
    for class_idx, class_name in enumerate(class_names):
        candidates = by_class.get(class_idx, [])
        if not candidates:
            candidates = fallback_by_class.get(class_idx, [])
            if candidates:
                _logger.warning("No val samples for %s; using %s.", class_name, fallback_name)
        if not candidates:
            _logger.warning("No samples for class %s", class_name)
            continue
        selected.append((*rng.choice(candidates), class_idx))
    return selected


def select_overview_cam_samples(rows, class_names, max_per_class, seed, prefer_slices=(3, 4, 5)):
    """Pick confidently correct samples per class (prefer central hippocampal slices)."""
    rng = random.Random(seed)
    selected = []
    for class_name in class_names:
        pool = [r for r in rows if r["true"] == class_name and r["correct"]]
        if prefer_slices:
            preferred = [r for r in pool if r.get("slice_idx") in prefer_slices]
            if preferred:
                pool = preferred
        pool.sort(key=lambda x: -x["pred_prob"])
        if not pool:
            pool = [r for r in rows if r["true"] == class_name]
            pool.sort(key=lambda x: -x["pred_prob"])
        rng.shuffle(pool[: max(max_per_class * 3, max_per_class)])
        for r in pool[:max_per_class]:
            true_idx = class_names.index(r["true"])
            selected.append((r["path"], r["true"], r["pred"], true_idx, true_idx, r))
    return selected


def _draw_cam_panel(ax, rgb_img, cam, title: str):
    ax.imshow(rgb_img)
    ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()


def save_gradcam_figure(model, samples, class_names, data_config, args, device, out_file, cam_target="true"):
    """samples: list of (path, split_name, true_idx) or misclassified tuple with meta."""
    if not samples:
        return
    target_layer = model.get_submodule(args.target_layer)
    gradcam = GradCam(model, target_layer)
    n = len(samples)
    ncol = min(4, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4.2 * nrow), squeeze=False)

    try:
        for ax_flat, item in zip(axes.flatten(), samples):
            if len(item) >= 6:
                image_path, true_name, pred_name, true_idx, pred_idx, meta = item
                cam_idx = pred_idx if cam_target == "pred" else true_idx
                title_true, title_pred = true_name, pred_name
            else:
                image_path, source_split, true_idx = item
                cam_idx = true_idx
                title_true = class_names[true_idx]
                title_pred = "—"
                source_split = item[1] if len(item) > 1 else ""

            image_tensor, rgb_img = image_to_tensor(image_path, data_config, device)
            with torch.enable_grad():
                cam, logits = gradcam(image_tensor, cam_idx)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred_idx_plot = int(np.argmax(probs))

            ax_flat.imshow(rgb_img)
            heatmap = ax_flat.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            ax_flat.set_axis_off()
            if len(item) >= 6:
                ax_flat.set_title(
                    f"TRUE: {title_true}\nPRED: {title_pred} ({meta['pred_prob']:.2f})\n"
                    f"CAM→{class_names[cam_idx]} | slice {meta.get('slice_idx', '?')}\n"
                    f"{os.path.basename(image_path)}",
                    fontsize=7,
                )
            else:
                ax_flat.set_title(
                    f"True: {title_true}\nPred: {class_names[pred_idx_plot]} ({probs[pred_idx_plot]:.2f})\n"
                    f"{source_split}: {os.path.basename(image_path)}",
                    fontsize=8,
                )
            fig.colorbar(heatmap, ax=ax_flat, fraction=0.046, pad=0.04)
        for ax in axes.flatten()[len(samples):]:
            ax.set_axis_off()
    finally:
        gradcam.close()

    fig.tight_layout()
    fig.savefig(out_file, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_gradcam_dual_overview(model, samples, class_names, data_config, args, device, out_file):
    """3 columns per sample: input | CAM@predicted | CAM@true label."""
    if not samples:
        return
    target_layer = model.get_submodule(args.target_layer)
    gradcam = GradCam(model, target_layer)
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.6 * n), squeeze=False)

    try:
        for row_i, item in enumerate(samples):
            image_path, true_name, pred_name, true_idx, pred_idx, meta = item
            image_tensor, rgb_img = image_to_tensor(image_path, data_config, device)
            with torch.enable_grad():
                cam_pred, logits = gradcam(image_tensor, pred_idx)
                gradcam.model.zero_grad(set_to_none=True)
                cam_true, _ = gradcam(image_tensor, true_idx)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            axes[row_i, 0].imshow(rgb_img)
            axes[row_i, 0].set_title(
                f"Input\n{true_name} | slice {meta.get('slice_idx', '?')}\n"
                f"{os.path.basename(image_path)}",
                fontsize=8,
            )
            axes[row_i, 0].axis("off")

            _draw_cam_panel(
                axes[row_i, 1], rgb_img, cam_pred,
                f"CAM @ PRED={pred_name} ({probs[pred_idx]:.2f})",
            )
            _draw_cam_panel(
                axes[row_i, 2], rgb_img, cam_true,
                f"CAM @ TRUE={true_name} ({probs[true_idx]:.2f})",
            )
            status = "OK" if meta["correct"] else "WRONG"
            fig.text(
                0.01, 1.0 - (row_i + 0.5) / n, status,
                fontsize=10, color="green" if meta["correct"] else "red",
                va="center", ha="left", weight="bold",
            )
    finally:
        gradcam.close()

    fig.suptitle(
        "Grad-CAM: vùng model chú ý (đỏ/vàng = trọng số cao) — so sánh pred vs true",
        fontsize=11, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_file, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _logger.info("Saved dual Grad-CAM overview: %s", out_file)


def save_gradcam_misclassified_individual(model, selected, class_names, data_config, args, device, out_dir):
    """One PNG per error: input | CAM@pred | CAM@true."""
    root = os.path.join(out_dir, "gradcam_misclassified")
    os.makedirs(root, exist_ok=True)
    target_layer = model.get_submodule(args.target_layer)
    gradcam = GradCam(model, target_layer)
    try:
        for item in selected:
            image_path, true_name, pred_name, true_idx, pred_idx, meta = item
            sub = os.path.join(root, f"{true_name}__pred_{pred_name}")
            os.makedirs(sub, exist_ok=True)
            out_file = os.path.join(sub, os.path.splitext(meta["basename"])[0] + "_cam.png")

            image_tensor, rgb_img = image_to_tensor(image_path, data_config, device)
            with torch.enable_grad():
                cam_pred, logits = gradcam(image_tensor, pred_idx)
                gradcam.model.zero_grad(set_to_none=True)
                cam_true, _ = gradcam(image_tensor, true_idx)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(rgb_img)
            axes[0].set_title(f"Input\n{true_name}→{pred_name}", fontsize=9)
            axes[0].axis("off")
            _draw_cam_panel(
                axes[1], rgb_img, cam_pred,
                f"CAM @ PRED={pred_name}\np={meta['pred_prob']:.2f}",
            )
            _draw_cam_panel(
                axes[2], rgb_img, cam_true,
                f"CAM @ TRUE={true_name}\np={probs[true_idx]:.2f}",
            )
            top_parts = [f"{meta['top1_pred']} {meta['top1_prob']:.2f}"]
            if "top2_pred" in meta:
                top_parts.append(f"{meta['top2_pred']} {meta['top2_prob']:.2f}")
            if "top3_pred" in meta:
                top_parts.append(f"{meta['top3_pred']} {meta['top3_prob']:.2f}")
            fig.suptitle(
                f"Top: {' | '.join(top_parts)} | slice {meta.get('slice_idx', '?')}",
                fontsize=8, y=1.02,
            )
            fig.tight_layout()
            fig.savefig(out_file, dpi=150, bbox_inches="tight")
            plt.close(fig)
    finally:
        gradcam.close()
    _logger.info("Saved individual Grad-CAM for %d images under %s", len(selected), root)


def run_gradcam(args, model, class_names, data_config, device, cam_rows):
    if not cam_rows:
        _logger.warning("No rows for Grad-CAM on split '%s'", args.cam_split)
        return

    fallback_samples = None
    if args.cam_fallback_split:
        try:
            if getattr(args, "preprocess_root", ""):
                fallback_dataset, _ = build_preprocess_dataset_and_loader(
                    args, data_config, device, args.cam_fallback_split,
                )
            else:
                fb_dir = os.path.join(args.data_dir, args.cam_fallback_split)
                if not os.path.isdir(fb_dir):
                    fallback_dataset = None
                else:
                    fallback_dataset = create_dataset(
                        "",
                        root=args.data_dir,
                        split=args.cam_fallback_split,
                        is_training=False,
                        class_map=args.class_map or None,
                        batch_size=args.batch_size,
                    )
            if fallback_dataset is not None:
                fallback_samples = dataset_samples(fallback_dataset)
        except FileNotFoundError:
            pass

    cam_dataset, _ = build_dataset_and_loader(args, data_config, device, args.cam_split)
    cam_samples = dataset_samples(cam_dataset)

    if args.cam_mode in ("overview", "both"):
        overview = select_overview_cam_samples(
            cam_rows, class_names, args.max_overview_per_class, args.seed,
        )
        if overview:
            out_dual = os.path.join(args.out_dir, "gradcam_overview_correct_dual.png")
            save_gradcam_dual_overview(
                model, overview, class_names, data_config, args, device, out_dual,
            )
        else:
            selected = select_one_sample_per_class(
                cam_samples, class_names, args.seed,
                fallback_samples=fallback_samples, fallback_name=args.cam_fallback_split,
            )
            out_overview = os.path.join(args.out_dir, args.cam_file)
            save_gradcam_figure(model, selected, class_names, data_config, args, device, out_overview)

    if args.cam_mode in ("misclassified", "both"):
        err_sel = select_misclassified_for_cam(
            cam_rows, class_names, args.max_misclassified_cam, args.max_per_error_pair, args.seed,
        )
        _logger.info("Grad-CAM on %d samples (%d misclassified)", len(err_sel), sum(1 for x in err_sel if not x[5]["correct"]))
        grid_path = os.path.join(args.out_dir, "gradcam_misclassified_grid.png")
        save_gradcam_figure(
            model, err_sel, class_names, data_config, args, device, grid_path, cam_target="pred",
        )
        save_gradcam_misclassified_individual(
            model, err_sel, class_names, data_config, args, device, args.out_dir,
        )
        dual_err = [x for x in err_sel if not x[5]["correct"]][: min(12, len(err_sel))]
        if dual_err:
            save_gradcam_dual_overview(
                model, dual_err, class_names, data_config, args, device,
                os.path.join(args.out_dir, "gradcam_misclassified_dual.png"),
            )
        _logger.info("Misclassified Grad-CAM grid: %s", grid_path)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    args = apply_train_config_to_args(args)

    device = torch.device(args.device)
    amp_context = (
        partial(torch.autocast, device_type=device.type, dtype=torch.float16)
        if args.amp
        else nullcontext
    )

    # Peek at first split for class names / model build
    first_split = args.splits[0]
    if getattr(args, "preprocess_root", ""):
        peek_dataset, _ = build_preprocess_dataset_and_loader(
            args, resolve_data_config(vars(args), verbose=False), device, first_split,
        )
    else:
        peek_dataset = create_dataset(
            "",
            root=args.data_dir,
            split=first_split,
            is_training=False,
            class_map=args.class_map or None,
            batch_size=args.batch_size,
        )
    class_names = display_class_names(args, peek_dataset, args.num_classes)
    num_classes = args.num_classes or len(class_names)
    if num_classes != len(class_names):
        _logger.warning("num_classes=%d but dataset has %d classes", num_classes, len(class_names))

    model = build_model(args, device, num_classes)
    data_config = resolve_data_config(vars(args), model=model, verbose=True)

    split_summaries = {}
    slice_stats_by_split = {}
    all_rows_for_cam = []

    if args.cam_only and args.cam_mode != "none":
        csv_path = os.path.join(args.out_dir, f"{args.cam_split}_results.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(
                f"--cam-only requires {csv_path}; run eval first or drop --cam-only."
            )
        cam_rows = load_results_rows_from_csv(csv_path)
        _logger.info("Loaded %d rows from %s for Grad-CAM", len(cam_rows), csv_path)
        run_gradcam(args, model, class_names, data_config, device, cam_rows)
        _logger.info("Done. Grad-CAM outputs in %s", args.out_dir)
        return

    for split in args.splits:
        if not getattr(args, "preprocess_root", ""):
            split_dir = os.path.join(args.data_dir, split)
            if not os.path.isdir(split_dir):
                _logger.warning("Skip split '%s': not found at %s", split, split_dir)
                continue

        _logger.info("=== Evaluating split: %s ===", split)
        try:
            dataset, loader = build_dataset_and_loader(args, data_config, device, split)
        except (FileNotFoundError, RuntimeError) as exc:
            _logger.warning("Skip split '%s': %s", split, exc)
            continue
        samples = dataset_samples(dataset)
        sample_paths = [path for path, _target in samples]

        results_path = os.path.join(args.out_dir, f"{split}_results.csv")
        metrics = validate(
            model, loader, device, amp_context, class_names, sample_paths, results_path,
        )
        rows = metrics["rows"]
        all_rows_for_cam.extend(rows)

        _logger.info("  samples: %d", metrics["total"])
        _logger.info(
            "  loss: %.4f | Acc@1: %.4f%% | Acc@2: %.4f%%",
            metrics["loss"], metrics["acc1"], metrics["acc2"],
        )
        for i, name in enumerate(class_names):
            mask = [r for r in rows if r["true"] == name]
            if not mask:
                continue
            ok = sum(1 for r in mask if r["correct"])
            _logger.info("    [%d] %-8s %4d/%4d  %6.2f%%", i, name, ok, len(mask), 100.0 * ok / len(mask))

        cm_path = os.path.join(args.out_dir, f"confusion_matrix_{split}.png")
        plot_confusion_matrix(metrics["confusion"], class_names, cm_path, title_suffix=f"({split})")

        slice_stats = analyze_slice_accuracy(rows, class_names, args.out_dir, split)
        slice_stats_by_split[split] = slice_stats

        subj = analyze_subject_majority_vote(rows, class_names, args.out_dir, split)

        summary = analyze_errors(rows, class_names, args.out_dir, split_name=split)
        summary["subject_majority_acc_pct"] = round(subj["acc_pct"], 2)
        summary["subject_majority_n"] = subj["n_subjects"]
        split_summaries[split] = summary

        _logger.info(
            "  Clinical acc: %.2f%% | Subject majority: %.2f%% (%d scans)",
            summary["acc_clinical_pct"], subj["acc_pct"], subj["n_subjects"],
        )
        if results_path:
            _logger.info("  Per-image CSV: %s", results_path)

        if args.copy_misclassified:
            export_misclassified_copies(rows, os.path.join(args.out_dir, split))

    slice_val = slice_stats_by_split.get("val", [])
    slice_test = slice_stats_by_split.get("test", [])
    write_improvement_notes(
        args.out_dir,
        slice_val,
        slice_test,
        split_summaries.get("val", {}),
        split_summaries.get("test", {}),
    )

    if args.cam_mode == "none":
        _logger.info("Done. Outputs in %s (Grad-CAM skipped; use --cam-mode both)", args.out_dir)
        return

    cam_rows = all_rows_for_cam
    if args.cam_split:
        split_csv = os.path.join(args.out_dir, f"{args.cam_split}_results.csv")
        if os.path.isfile(split_csv):
            cam_rows = load_results_rows_from_csv(split_csv)
        else:
            cam_rows = [r for r in all_rows_for_cam if f"/{args.cam_split}/" in r.get("path", "").replace("\\", "/")]
    run_gradcam(args, model, class_names, data_config, device, cam_rows)
    _logger.info("Done. Outputs in %s", args.out_dir)


if __name__ == "__main__":
    main()
