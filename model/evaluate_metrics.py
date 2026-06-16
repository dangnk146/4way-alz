#!/usr/bin/env python3
"""
Evaluate a trained checkpoint and output metrics:
  Accuracy, Precision (macro), Sensitivity/Recall (macro), Specificity (macro), F1 (macro), AUC (macro OvR)

For multiview mamba2vision (12/6 class): slice-level Acc@1 / Acc@4 (same as train val).
  Per-class recall/precision + confusion matrix + ROC/AUC charts saved under val/.

Outputs in <checkpoint_dir>/val/:
  metrics.csv              — overall summary
  per_class_metrics.csv    — recall/precision/F1/AUC per class
  metrics.json             — full metrics dict
  confusion_matrix.png
  confusion_matrix_normalized.png
  roc_curves.png
  (multiview 12-class also writes *_clinical.* for CN/EMCI/LMCI/AD collapse)

Usage:
  python mamba2vision/evaluate_metrics.py \
    --checkpoint <path> \
    ...
    [--output-csv <path>]   # default: <checkpoint_dir>/val/metrics.csv
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: F401
from models import create_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PREPROCESS_VIEW_DIRS = {
    "axial": "axial",
    "oblique_coronal_hippo": "oblique_coronal_hippo",
    "oblique_coronal": "oblique_coronal",
    "sagittal": "sagittalAD",
}


def load_model_from_ckpt(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", None)
    model_name = ckpt_args.model if ckpt_args and hasattr(ckpt_args, "model") else "mamba2vision_T2"

    state_dict = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    model_kwargs = {}
    if ckpt_args:
        if hasattr(ckpt_args, "num_classes") and ckpt_args.num_classes:
            model_kwargs["num_classes"] = ckpt_args.num_classes
        if hasattr(ckpt_args, "slice_fea_mode"):
            model_kwargs["slice_fea_mode"] = ckpt_args.slice_fea_mode
        if hasattr(ckpt_args, "slice_mamba2_depth"):
            model_kwargs["slice_mamba2_depth"] = ckpt_args.slice_mamba2_depth

    agg_key = "fea_axial.agg_weight"
    if agg_key in state_dict:
        model_kwargs["slices_per_view"] = state_dict[agg_key].shape[0]
    head_key = "head.weight"
    if head_key in state_dict:
        model_kwargs["num_classes"] = state_dict[head_key].shape[0]
    pe_key_shared = "encoder.backbone.patch_embed.conv_down.0.weight"
    pe_key_axial = "encoder_axial.backbone.patch_embed.conv_down.0.weight"
    for pk in [pe_key_shared, pe_key_axial]:
        if pk in state_dict:
            model_kwargs["in_chans"] = state_dict[pk].shape[1]
            break

    model = create_model(model_name, **model_kwargs)
    model.load_state_dict(state_dict, strict=False)
    model.eval().to(device)
    return model, ckpt_args, model_name


def _subject_id_from_sample_path(path: str) -> str:
    norm = (path or "").replace("\\", "/")
    if "/raw/" in norm:
        after_raw = norm.split("/raw/", 1)[1]
        parts = after_raw.split("/")
        idx = 0
        while idx < len(parts) - 1:
            p = parts[idx]
            if p.upper() in ("AIBL", "ADNI", "ADNI1", "ADNI2", "ADNI3", "RAW") or (
                p.startswith("adni") and p[-1:].isdigit()
            ):
                idx += 1
            else:
                break
        scan_folder = parts[idx] if idx < len(parts) else parts[0]
        if scan_folder:
            return scan_folder

    base = os.path.basename(path or "")
    m = re.match(r"^(\d+_S_\d+_\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}(?:\.\d+)?)", base)
    if m:
        return m.group(1)
    m = re.match(r"^(\d+_S_\d+)", base)
    if m:
        return m.group(1)
    m = re.match(r"^(.+)_\d{2}\.png$", base, re.IGNORECASE)
    if m:
        return m.group(1)
    return base



def slice_topk_accuracy(y_true: np.ndarray, y_probs: np.ndarray, k: int) -> float:
    """Match train.py val Acc@k on slice-level composite labels."""
    if len(y_true) == 0:
        return 0.0
    k = min(int(k), y_probs.shape[1])
    if k <= 1:
        return 100.0 * float(np.mean(y_probs.argmax(axis=1) == y_true))
    topk = np.argsort(-y_probs, axis=1)[:, :k]
    hits = sum(int(t in topk[i]) for i, t in enumerate(y_true))
    return 100.0 * hits / len(y_true)


def print_subject_vote_aux(
    sample_paths: list[str],
    composite_targets: list[int],
    composite_preds: list[int],
    num_base: int,
) -> None:
    """Optional log — same auxiliary metric as train val (clinical majority vote)."""
    clin_t = [int(t) % num_base for t in composite_targets]
    clin_p = [int(p) % num_base for p in composite_preds]
    by_scan: dict[str, list[int]] = defaultdict(list)
    for i, path in enumerate(sample_paths):
        by_scan[_subject_id_from_sample_path(path)].append(i)
    if not by_scan:
        return
    correct = 0
    for idxs in by_scan.values():
        true_label = Counter([clin_t[j] for j in idxs]).most_common(1)[0][0]
        vote_pred = Counter([clin_p[j] for j in idxs]).most_common(1)[0][0]
        if vote_pred == true_label:
            correct += 1
    acc = 100.0 * correct / len(by_scan)
    avg_slices = len(composite_targets) / len(by_scan)
    print(
        f"  [aux] Subject slice vote (clinical {num_base}-class): "
        f"Acc@1={acc:.2f}% ({len(by_scan)} scans, avg {avg_slices:.1f} slices/scan)"
    )


def build_htfv_loader(args, ckpt_args, view_names: list[str]):
    """Scan-level HTFV loader — same manifest/split resolution as train.py."""
    from utils.preprocess_slice_dataset import (
        PreprocessTriViewDataset,
        load_preprocessing_logs_for_roots,
        load_scan_splits_json,
        load_scan_splits_meta,
        parse_fusion_slice_indices,
        resolve_loader_class_map,
        resolve_preprocess_roots,
    )
    from utils.triview_dataset import build_triview_transform

    split_meta = load_scan_splits_meta(args.scan_splits_json)
    roots = resolve_preprocess_roots(args.preprocess_root, split_meta)
    manifest_index = load_preprocessing_logs_for_roots(roots)
    splits = load_scan_splits_json(args.scan_splits_json)

    loader_args = SimpleNamespace(
        class_map=None,
        binary_task=args.binary_task or "",
    )
    class_to_idx = resolve_loader_class_map(loader_args, split_meta)
    clinical_classes = split_meta.get("clinical_classes")

    if ckpt_args and getattr(ckpt_args, "fusion_slice_indices", None):
        slice_indices = parse_fusion_slice_indices(ckpt_args.fusion_slice_indices)
    else:
        slice_indices = parse_fusion_slice_indices("")

    val_tf = build_triview_transform(False, 224, IMAGENET_MEAN, IMAGENET_STD, crop_pct=1.0)
    dataset = PreprocessTriViewDataset(
        preprocess_roots=roots,
        rel_path_scans=splits.get(args.split, []),
        manifest_index=manifest_index,
        view_names=view_names,
        slice_indices=slice_indices,
        class_to_idx=class_to_idx,
        clinical_classes=clinical_classes,
        transform=val_tf,
        tissue=args.preprocess_tissue,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.htfv_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset


@torch.no_grad()
def evaluate_htfv_from_loader(model, loader, device):
    y_true, y_pred, y_probs_list = [], [], []
    from tqdm import tqdm

    for inputs, targets in tqdm(loader, desc="Evaluating (batched scans)", ncols=80, leave=False):
        inputs = inputs.to(device, non_blocking=True)
        logits = model(inputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        targets_np = targets.cpu().numpy()
        for i in range(len(targets_np)):
            y_true.append(int(targets_np[i]))
            y_pred.append(int(preds[i]))
            y_probs_list.append(probs[i])

    return np.array(y_true), np.array(y_pred), np.array(y_probs_list)


def build_multiview_loader(args, view_names: list[str], num_classes: int):
    from utils.preprocess_slice_dataset import (
        MultiViewPreprocessSliceDataset,
        load_preprocessing_logs_for_roots,
        load_scan_splits_json,
        load_scan_splits_meta,
        parse_multiview_view_keys,
        resolve_loader_class_map,
        resolve_preprocess_roots,
    )
    from utils.triview_dataset import build_triview_transform

    split_meta = load_scan_splits_meta(args.scan_splits_json)
    roots = resolve_preprocess_roots(args.preprocess_root, split_meta)
    manifest_index = load_preprocessing_logs_for_roots(roots)
    splits = load_scan_splits_json(args.scan_splits_json)

    loader_args = SimpleNamespace(
        class_map=None,
        binary_task=args.binary_task or "",
    )
    clinical_map = resolve_loader_class_map(loader_args, split_meta)
    clinical_classes = split_meta.get("clinical_classes")
    if args.binary_task:
        from utils.preprocess_slice_dataset import resolve_clinical_config
        clinical_classes = resolve_clinical_config(binary_task=args.binary_task)["clinical_classes"]

    val_tf = build_triview_transform(False, 224, IMAGENET_MEAN, IMAGENET_STD, crop_pct=1.0)
    multiview_views = list(parse_multiview_view_keys(",".join(view_names)))

    dataset = MultiViewPreprocessSliceDataset(
        preprocess_roots=roots,
        rel_path_scans=splits.get(args.split, []),
        manifest_index=manifest_index,
        views=multiview_views,
        class_to_idx=clinical_map,
        clinical_classes=clinical_classes,
        tissue=args.preprocess_tissue,
        transform=val_tf,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset


@torch.no_grad()
def evaluate_multiview_batched(model, loader, dataset, device):
    """Slice-level inference — same unit as train.py val (one PNG = one sample)."""
    sample_paths = [path for path, _ in dataset.samples]
    composite_targets: list[int] = []
    composite_preds: list[int] = []
    composite_probs: list[np.ndarray] = []

    from tqdm import tqdm
    pbar = tqdm(loader, desc="Evaluating (batched slices)", ncols=80, leave=False)

    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs = inputs.to(device, non_blocking=True)
        logits = model(inputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        targets_np = targets.cpu().numpy()

        batch_size = inputs.size(0)
        base = batch_idx * loader.batch_size
        for i in range(batch_size):
            idx = base + i
            if idx >= len(sample_paths):
                break
            composite_targets.append(int(targets_np[i]))
            composite_preds.append(int(preds[i]))
            composite_probs.append(probs[i])

    if len(composite_targets) != len(sample_paths):
        print(f"  [WARN] slice count mismatch: {len(composite_targets)} vs {len(sample_paths)}")

    y_true = np.array(composite_targets)
    y_pred = np.array(composite_preds)
    y_probs = np.array(composite_probs)
    return y_true, y_pred, y_probs, sample_paths


def find_scan_dir(scan_id, roots):
    parts = scan_id.split("/")
    if len(parts) >= 3 and parts[1] == "raw":
        dataset_tag = parts[0]
        scan_folder = "/".join(parts[2:])
        for root in roots:
            root_tag = os.path.basename(os.path.dirname(os.path.abspath(root)))
            if root_tag == dataset_tag:
                c = os.path.join(root, "raw", scan_folder)
                if os.path.isdir(c):
                    return c
        for root in roots:
            c = os.path.join(root, "raw", scan_folder)
            if os.path.isdir(c):
                return c
    for root in roots:
        c = os.path.join(root, "raw", scan_id)
        if os.path.isdir(c):
            return c
    return ""


def load_scan_batch_tensors(scan_dirs, view_names, tissue, num_slices, transform):
    """Load a batch of scans → (B, 3, S, C, H, W)."""
    batch_tensors = []
    for scan_dir in scan_dirs:
        all_view_tensors = []
        for vn in view_names:
            vdir = PREPROCESS_VIEW_DIRS.get(vn, vn)
            vpath = os.path.join(scan_dir, vdir)
            slices = []
            for s in range(num_slices):
                fname = f"{s:02d}_gm.png" if tissue == "gm" else f"{s:02d}.png"
                fpath = os.path.join(vpath, fname)
                if os.path.isfile(fpath):
                    from PIL import Image
                    img = Image.open(fpath).convert("RGB")
                else:
                    from PIL import Image
                    img = Image.new("RGB", (224, 224))
                slices.append(transform(img))
            all_view_tensors.append(torch.stack(slices))
        batch_tensors.append(torch.stack(all_view_tensors))  # (3, S, C, H, W)
    return torch.stack(batch_tensors, dim=0)  # (B, 3, S, C, H, W)


@torch.no_grad()
def evaluate_htfv_batched(model, scan_jobs, view_names, tissue, num_slices, transform, device, batch_size):
    y_true, y_pred, y_probs_list = [], [], []

    from tqdm import tqdm
    for start in tqdm(range(0, len(scan_jobs), batch_size), desc="Evaluating (batched scans)", ncols=80):
        chunk = scan_jobs[start:start + batch_size]
        scan_dirs = [job[1] for job in chunk]
        true_indices = [job[0] for job in chunk]

        inp = load_scan_batch_tensors(scan_dirs, view_names, tissue, num_slices, transform)
        inp = inp.to(device, non_blocking=True)
        logits = model(inp)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()

        for i, true_idx in enumerate(true_indices):
            y_true.append(true_idx)
            y_pred.append(int(preds[i]))
            y_probs_list.append(probs[i])

    return np.array(y_true), np.array(y_pred), np.array(y_probs_list)


def compute_metrics(y_true, y_pred, y_probs, num_classes):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,
    )

    labels = list(range(num_classes))
    acc = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0, labels=labels) * 100
    sensitivity = recall_score(y_true, y_pred, average="macro", zero_division=0, labels=labels) * 100
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels) * 100

    precision_per = precision_score(y_true, y_pred, average=None, zero_division=0, labels=labels) * 100
    recall_per = recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels) * 100
    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0, labels=labels) * 100

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specificities = []
    specificity_per = []
    for c in range(num_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificities.append(spec)
        specificity_per.append(spec * 100)
    specificity = np.mean(specificities) * 100

    auc_per = np.zeros(num_classes, dtype=np.float64)
    try:
        if num_classes == 2:
            auc_val = roc_auc_score(y_true, y_probs[:, 1]) * 100
            auc_per[:] = auc_val
            auc = auc_val
        else:
            auc_per = roc_auc_score(
                y_true, y_probs, multi_class="ovr", average=None, labels=labels,
            ) * 100
            auc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro") * 100
    except (ValueError, IndexError):
        auc = 0.0

    support = cm.sum(axis=1).astype(int)

    return {
        "accuracy": acc,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "auc": auc,
        "precision_per": precision_per,
        "recall_per": recall_per,
        "f1_per": f1_per,
        "specificity_per": specificity_per,
        "auc_per": auc_per,
        "support": support,
        "confusion_matrix": cm,
    }


def collapse_multiview_to_clinical(y_true, y_pred, y_probs, num_base: int):
    """Aggregate composite multiview labels/probs to clinical classes."""
    y_true_c = y_true % num_base
    y_pred_c = y_pred % num_base
    num_views = y_probs.shape[1] // num_base
    y_probs_c = np.zeros((len(y_true), num_base), dtype=np.float64)
    for v in range(num_views):
        for c in range(num_base):
            y_probs_c[:, c] += y_probs[:, v * num_base + c]
    row_sums = y_probs_c.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 0, 1.0, row_sums)
    y_probs_c = y_probs_c / row_sums
    return y_true_c, y_pred_c, y_probs_c


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: str, title: str = ""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [WARN] matplotlib not installed; skip confusion matrix plot.")
        return

    n = len(class_names)
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    cm_pct = 100.0 * cm.astype(np.float64) / row_sums

    fig, ax = plt.subplots(figsize=(max(8, n * 1.35), max(7, n * 1.1)), dpi=160)
    tick_fs = 7 if n >= 12 else 10
    cell_fs = 7 if n >= 12 else 10
    im = ax.imshow(cm_pct, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(n):
        row_sum = max(int(cm[i].sum()), 1)
        for j in range(n):
            cnt = int(cm[i, j])
            pct = 100.0 * cnt / row_sum
            txt = f"{cnt}\n({pct:.0f}%)" if cnt else "0"
            color = "white" if cm_pct[i, j] > 50 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=cell_fs)
    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.set_title(title or "Confusion matrix", fontsize=12, pad=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(y_true, y_probs, class_names: list[str], save_path: str, title: str = ""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import auc, roc_curve
        from sklearn.preprocessing import label_binarize
    except ImportError:
        print("  [WARN] matplotlib/sklearn not installed; skip ROC plot.")
        return

    num_classes = len(class_names)
    if num_classes == 2:
        targets_bin = np.zeros((len(y_true), 2))
        targets_bin[:, 0] = 1.0 - y_true
        targets_bin[:, 1] = y_true
    else:
        targets_bin = label_binarize(y_true, classes=list(range(num_classes)))
        if targets_bin.shape[1] < num_classes:
            pad = np.zeros((len(y_true), num_classes - targets_bin.shape[1]))
            targets_bin = np.hstack([targets_bin, pad])

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0", "#795548", "#607D8B"]
    for i, name in enumerate(class_names):
        if targets_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(targets_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title or "ROC curves (One-vs-Rest)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_val_report(
    output_dir: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    *,
    suffix: str = "",
    title_prefix: str = "",
    accuracy_override: float | None = None,
) -> dict:
    """Write per-class CSV, JSON, confusion matrix and ROC charts."""
    num_classes = len(class_names)
    metrics = compute_metrics(y_true, y_pred, y_probs, num_classes)
    if accuracy_override is not None:
        metrics["accuracy"] = accuracy_override

    os.makedirs(output_dir, exist_ok=True)
    sfx = suffix or ""

    def out(name: str) -> str:
        base, ext = os.path.splitext(name)
        return os.path.join(output_dir, f"{base}{sfx}{ext}")

    # Print per-class table
    print(f"\n  Per-class metrics{(' (' + title_prefix.rstrip() + ')') if title_prefix else ''}:")
    print(f"  {'Class':<18} {'Recall':>8} {'Prec':>8} {'F1':>8} {'Spec':>8} {'AUC':>8} {'N':>8}")
    print("  " + "-" * 72)
    for i, name in enumerate(class_names):
        print(
            f"  {name:<18} {metrics['recall_per'][i]:>7.2f}% {metrics['precision_per'][i]:>7.2f}% "
            f"{metrics['f1_per'][i]:>7.2f}% {metrics['specificity_per'][i]:>7.2f}% "
            f"{metrics['auc_per'][i]:>7.2f}% {int(metrics['support'][i]):>8d}"
        )

    # per_class_metrics.csv
    per_class_csv = out("per_class_metrics.csv")
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "recall", "precision", "f1", "specificity", "auc", "support"])
        for i, name in enumerate(class_names):
            writer.writerow([
                name,
                f"{metrics['recall_per'][i]:.2f}",
                f"{metrics['precision_per'][i]:.2f}",
                f"{metrics['f1_per'][i]:.2f}",
                f"{metrics['specificity_per'][i]:.2f}",
                f"{metrics['auc_per'][i]:.2f}",
                int(metrics["support"][i]),
            ])
        writer.writerow([
            "MACRO",
            f"{metrics['sensitivity']:.2f}",
            f"{metrics['precision']:.2f}",
            f"{metrics['f1']:.2f}",
            f"{metrics['specificity']:.2f}",
            f"{metrics['auc']:.2f}",
            int(len(y_true)),
        ])
    print(f"  Saved: {per_class_csv}")

    # JSON
    json_path = out("metrics.json")
    payload = {
        "accuracy": float(metrics["accuracy"]),
        "precision_macro": float(metrics["precision"]),
        "recall_macro": float(metrics["sensitivity"]),
        "specificity_macro": float(metrics["specificity"]),
        "f1_macro": float(metrics["f1"]),
        "auc_macro": float(metrics["auc"]),
        "n_samples": int(len(y_true)),
        "class_names": class_names,
        "per_class": {
            class_names[i]: {
                "recall": float(metrics["recall_per"][i]),
                "precision": float(metrics["precision_per"][i]),
                "f1": float(metrics["f1_per"][i]),
                "specificity": float(metrics["specificity_per"][i]),
                "auc": float(metrics["auc_per"][i]),
                "support": int(metrics["support"][i]),
            }
            for i in range(num_classes)
        },
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved: {json_path}")

    cm = metrics["confusion_matrix"]
    acc_title = f"Acc={metrics['accuracy']:.2f}%"
    cm_path = out("confusion_matrix.png")
    _plot_confusion_matrix(cm, class_names, cm_path, title=f"{title_prefix}Confusion matrix ({acc_title})")
    print(f"  Saved: {cm_path}")

    roc_path = out("roc_curves.png")
    _plot_roc_curves(y_true, y_probs, class_names, roc_path, title=f"{title_prefix}ROC (OvR)")
    print(f"  Saved: {roc_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--preprocess-root", required=True)
    parser.add_argument("--scan-splits-json", required=True)
    parser.add_argument("--preprocess-tissue", default="gm")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--class-names", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--model-tag", default="")
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--view-names", default="axial,oblique_coronal,sagittal")
    parser.add_argument("--multiview", action="store_true", help="Multiview slice-level mamba2 (Acc@1 on composite labels)")
    parser.add_argument("--triview", action="store_true", help="HTFV scan-level model")
    parser.add_argument("--binary-task", default="")
    parser.add_argument("--batch-size", type=int, default=112, help="Slice batch size for multiview (match train -vb)")
    parser.add_argument("--htfv-batch-size", type=int, default=8, help="Scan batch size for HTFV")
    parser.add_argument("-j", "--workers", type=int, default=4, help="DataLoader workers for multiview")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.output_csv:
        args.output_csv = os.path.join(
            os.path.dirname(os.path.abspath(args.checkpoint)), "val", "metrics.csv",
        )
    val_dir = os.path.dirname(os.path.abspath(args.output_csv))

    class_names = args.class_names.split(",")
    view_names = [v.strip() for v in args.view_names.split(",") if v.strip()]
    num_classes = args.num_classes
    device = args.device

    print(f"Loading: {args.checkpoint}")
    model, ckpt_args, model_name = load_model_from_ckpt(args.checkpoint, device)
    print(f"  model={model_name}, output_classes={model.head.weight.shape[0] if hasattr(model, 'head') else '?'}")

    is_htfv = args.triview or hasattr(model, "fea_axial")
    is_multiview = args.multiview
    model_num_cls = (
        model.head.weight.shape[0] if hasattr(model, "head") else getattr(model, "num_classes", num_classes)
    )
    acc_top4 = ""
    summary_metrics = None
    summary_class_names = class_names

    if is_multiview and not is_htfv:
        loader, dataset = build_multiview_loader(args, view_names, num_classes)
        num_base = getattr(dataset, "num_base_classes", num_classes)
        print(f"  multiview: {len(dataset)} slices, batch_size={args.batch_size}, workers={args.workers}")
        y_true, y_pred, y_probs, sample_paths = evaluate_multiview_batched(
            model, loader, dataset, device,
        )
        eval_num_classes = model_num_cls
        secondary_k = 4 if model_num_cls >= 4 and model_num_cls % max(num_base, 1) == 0 else min(2, model_num_cls)
        slice_acc1 = slice_topk_accuracy(y_true, y_probs, 1)
        slice_acc_k = slice_topk_accuracy(y_true, y_probs, secondary_k)
        print_subject_vote_aux(sample_paths, y_true.tolist(), y_pred.tolist(), num_base)
        acc_top4 = f"{slice_acc_k:.2f}" if secondary_k == 4 else ""
        unit_label = "slices"

        composite_names = list(getattr(dataset, "classes", None) or [
            f"cls{i}" for i in range(eval_num_classes)
        ])
        if eval_num_classes > len(class_names):
            y_tc, y_pc, y_pprob = collapse_multiview_to_clinical(y_true, y_pred, y_probs, num_base)
            summary_metrics = save_val_report(
                val_dir, y_tc, y_pc, y_pprob, class_names,
                title_prefix="Clinical ",
            )
            save_val_report(
                val_dir, y_true, y_pred, y_probs, composite_names,
                suffix="_composite",
                title_prefix="Composite ",
                accuracy_override=slice_acc1,
            )
            summary_class_names = class_names
        else:
            summary_metrics = save_val_report(
                val_dir, y_true, y_pred, y_probs, composite_names,
                accuracy_override=slice_acc1,
            )
            summary_class_names = composite_names
    elif is_htfv:
        loader, dataset = build_htfv_loader(args, ckpt_args, view_names)
        print(f"  htfv: {len(dataset)} scans, batch_size={args.htfv_batch_size}")
        y_true, y_pred, y_probs = evaluate_htfv_from_loader(model, loader, device)
        unit_label = "scans"
        if len(y_true) == 0:
            print("  [ERROR] No valid HTFV predictions (check split JSON + preprocess paths).")
            return
        summary_metrics = save_val_report(val_dir, y_true, y_pred, y_probs, class_names)
        summary_class_names = class_names
    else:
        print("  [ERROR] Specify --multiview or --triview")
        return

    if len(y_true) == 0 or summary_metrics is None:
        print("  [ERROR] No valid predictions!")
        return

    metrics = summary_metrics
    print(f"  Fold {args.fold} | {args.model_tag}")
    if is_multiview and not is_htfv:
        line = f"    Acc@1={metrics['accuracy']:.2f}%"
        if acc_top4:
            line += f"  Acc@4={acc_top4}%"
        line += f"  (n={len(y_true)} {unit_label})"
        print(line)
        print(
            f"    Prec={metrics['precision']:.2f}%  Recall={metrics['sensitivity']:.2f}%  "
            f"Spec={metrics['specificity']:.2f}%  F1={metrics['f1']:.2f}%  "
            f"AUC={metrics['auc']:.2f}%"
        )
    else:
        print(
            f"    Acc@1={metrics['accuracy']:.2f}%  Prec={metrics['precision']:.2f}%  "
            f"Recall={metrics['sensitivity']:.2f}%  Spec={metrics['specificity']:.2f}%  "
            f"F1={metrics['f1']:.2f}%  AUC={metrics['auc']:.2f}%  (n={len(y_true)} {unit_label})"
        )

    os.makedirs(val_dir, exist_ok=True)
    fieldnames = [
        "fold", "model_tag", "accuracy", "acc_top4",
        "precision", "recall", "specificity", "f1", "auc", "n_samples",
    ]
    for name in summary_class_names:
        fieldnames.append(f"recall_{name}")
    row = {
        "fold": args.fold,
        "model_tag": args.model_tag,
        "accuracy": f"{metrics['accuracy']:.2f}",
        "acc_top4": acc_top4,
        "precision": f"{metrics['precision']:.2f}",
        "recall": f"{metrics['sensitivity']:.2f}",
        "specificity": f"{metrics['specificity']:.2f}",
        "f1": f"{metrics['f1']:.2f}",
        "auc": f"{metrics['auc']:.2f}",
        "n_samples": len(y_true),
    }
    for i, name in enumerate(summary_class_names):
        row[f"recall_{name}"] = f"{metrics['recall_per'][i]:.2f}"
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(row)
    print(f"  Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
