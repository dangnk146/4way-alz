#!/usr/bin/env python3
"""
Evaluate HTFV model on test set and save comprehensive metrics:
  - Accuracy, F1, Precision, Recall (per-class + macro/weighted)
  - Sensitivity, Specificity (per-class)
  - AUC (One-vs-Rest, per-class + macro)
  - Confusion Matrix (plot + CSV)

Usage:
  python mamba2vision/evaluate_test.py \
    --checkpoint ../output/train/4class_htfv_gm_frozen/.../checkpoint-4.pth.tar \
    --preprocess-root ./adni1/preprocess,./adni2/preprocess,./adni3/preprocess \
    --scan-splits-json ./adni123/preprocess/scan_splits_4class_adni123_70_15_15_lastcn_emci_lmci_ad.json \
    --preprocess-tissue gm \
    --view-names axial,oblique_coronal,sagittal \
    --num-classes 4 \
    --class-names CN,EMCI,LMCI,AD \
    --output-dir ../output/train/test/4class_htfv
"""

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: F401
from models import create_model


def load_model(checkpoint_path: str, device: str = "cpu", model_name_override: str = "", num_classes_override: int = None):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get("args", None)

    model_name = model_name_override or "htfv_mamba2_vision_t2"
    if not model_name_override and args and hasattr(args, "model"):
        model_name = args.model

    model_kwargs = {"num_classes": 4}
    if num_classes_override is not None:
        model_kwargs["num_classes"] = num_classes_override
    elif args:
        if hasattr(args, "num_classes") and args.num_classes:
            model_kwargs["num_classes"] = args.num_classes

    state_dict = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    # Infer HTFV-specific params only for htfv models
    if "htfv" in model_name:
        pe_key = "encoder_axial.backbone.patch_embed.conv_down.0.weight"
        if pe_key in state_dict:
            model_kwargs["in_chans"] = state_dict[pe_key].shape[1]
        agg_key = "fea_axial.agg_weight"
        if agg_key in state_dict:
            model_kwargs["slices_per_view"] = state_dict[agg_key].shape[0]
        if args and hasattr(args, "slice_fea_mode"):
            model_kwargs["slice_fea_mode"] = args.slice_fea_mode
        if args and hasattr(args, "slice_mamba2_depth"):
            model_kwargs["slice_mamba2_depth"] = args.slice_mamba2_depth

    model = create_model(model_name, **model_kwargs)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    return model, args


def build_test_loader(args, ckpt_args):
    from utils.preprocess_slice_dataset import (
        PreprocessTriViewDataset,
        PreprocessSliceDataset,
        load_preprocessing_logs_for_roots,
        load_scan_splits_json,
        load_scan_splits_meta,
        resolve_preprocess_roots,
        parse_fusion_slice_indices,
        PREPROCESS_VIEW_DIRS,
    )
    from torchvision import transforms

    split_meta = load_scan_splits_meta(args.scan_splits_json)
    roots = resolve_preprocess_roots(args.preprocess_root, split_meta)
    splits = load_scan_splits_json(args.scan_splits_json)
    test_scans = splits.get("test", []) or splits.get("val", [])
    if not test_scans:
        test_scans = splits.get("val", [])
    print(f"  Test scans: {len(test_scans)}")

    manifest_index = load_preprocessing_logs_for_roots(roots)

    # Build class_to_idx
    class_names = args.class_names.split(",")
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    view_names = args.view_names.split(",")

    # Single-view mode (e.g. --view-names axial)
    if len(view_names) == 1:
        view_subdir = PREPROCESS_VIEW_DIRS.get(view_names[0], view_names[0])
        dataset = PreprocessSliceDataset(
            preprocess_roots=roots,
            rel_path_scans=test_scans,
            manifest_index=manifest_index,
            view_subdir=view_subdir,
            class_to_idx=class_to_idx,
            transform=transform,
            tissue=args.preprocess_tissue,
        )
    else:
        # Tri-view mode
        slices_per_view = 20
        if ckpt_args and hasattr(ckpt_args, "fusion_slice_indices") and ckpt_args.fusion_slice_indices:
            slice_indices = [int(x) for x in ckpt_args.fusion_slice_indices.split(",")]
        else:
            slice_indices = list(range(slices_per_view))

        dataset = PreprocessTriViewDataset(
            preprocess_roots=roots,
            rel_path_scans=test_scans,
            manifest_index=manifest_index,
            view_names=view_names,
            slice_indices=slice_indices,
            class_to_idx=class_to_idx,
            transform=transform,
            tissue=args.preprocess_tissue,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
    )
    return loader, test_scans


@torch.no_grad()
def run_inference(model, loader, device, num_classes):
    all_targets = []
    all_preds = []
    all_probs = []

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        probs = F.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)

        all_targets.extend(targets.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.append(probs.cpu().numpy())

        if (batch_idx + 1) % 20 == 0:
            print(f"  Batch {batch_idx + 1}/{len(loader)}")

    all_probs = np.concatenate(all_probs, axis=0)
    return np.array(all_targets), np.array(all_preds), all_probs


def compute_metrics(targets, preds, probs, class_names, output_dir):
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        confusion_matrix,
        classification_report,
        roc_auc_score,
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    num_classes = len(class_names)
    os.makedirs(output_dir, exist_ok=True)

    # ── Overall metrics ──
    acc = accuracy_score(targets, preds)
    f1_macro = f1_score(targets, preds, average="macro")
    f1_weighted = f1_score(targets, preds, average="weighted")
    precision_macro = precision_score(targets, preds, average="macro")
    recall_macro = recall_score(targets, preds, average="macro")

    # ── Per-class metrics ──
    f1_per = f1_score(targets, preds, average=None, labels=range(num_classes))
    precision_per = precision_score(targets, preds, average=None, labels=range(num_classes))
    recall_per = recall_score(targets, preds, average=None, labels=range(num_classes))

    # ── Sensitivity & Specificity ──
    cm = confusion_matrix(targets, preds, labels=range(num_classes))
    sensitivity = np.zeros(num_classes)
    specificity = np.zeros(num_classes)
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sensitivity[i] = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity[i] = tn / (tn + fp) if (tn + fp) > 0 else 0

    # ── AUC (One-vs-Rest) ──
    try:
        if num_classes == 2:
            auc_macro = roc_auc_score(targets, probs[:, 1])
            auc_per = np.array([auc_macro, auc_macro])
        else:
            auc_per = roc_auc_score(targets, probs, multi_class="ovr", average=None, labels=range(num_classes))
            auc_macro = roc_auc_score(targets, probs, multi_class="ovr", average="macro")
    except Exception as e:
        print(f"  [WARN] AUC computation failed: {e}")
        auc_per = np.zeros(num_classes)
        auc_macro = 0.0

    # ── Print results ──
    print("\n" + "=" * 70)
    print("TEST EVALUATION RESULTS")
    print("=" * 70)
    print(f"\n  Overall Accuracy:    {acc * 100:.2f}%")
    print(f"  F1 (macro):          {f1_macro:.4f}")
    print(f"  F1 (weighted):       {f1_weighted:.4f}")
    print(f"  Precision (macro):   {precision_macro:.4f}")
    print(f"  Recall (macro):      {recall_macro:.4f}")
    print(f"  AUC (macro, OvR):    {auc_macro:.4f}")

    print(f"\n  {'Class':<10} {'Acc':>7} {'F1':>7} {'Prec':>7} {'Recall':>7} {'Sens':>7} {'Spec':>7} {'AUC':>7}")
    print("  " + "-" * 62)
    for i, name in enumerate(class_names):
        cls_acc = cm[i, i] / cm[i, :].sum() * 100 if cm[i, :].sum() > 0 else 0
        print(
            f"  {name:<10} {cls_acc:>6.2f}% {f1_per[i]:>7.4f} {precision_per[i]:>7.4f} "
            f"{recall_per[i]:>7.4f} {sensitivity[i]:>7.4f} {specificity[i]:>7.4f} {auc_per[i]:>7.4f}"
        )

    print(f"\n  Confusion Matrix:")
    header = "  " + " " * 10 + "".join(f"{n:>8}" for n in class_names) + "  (pred →)"
    print(header)
    for i, name in enumerate(class_names):
        row = "  " + f"{name:<10}" + "".join(f"{cm[i, j]:>8d}" for j in range(num_classes))
        print(row)
    print("  (true ↓)")

    # ── Save metrics to JSON ──
    metrics_dict = OrderedDict([
        ("accuracy", float(acc)),
        ("f1_macro", float(f1_macro)),
        ("f1_weighted", float(f1_weighted)),
        ("precision_macro", float(precision_macro)),
        ("recall_macro", float(recall_macro)),
        ("auc_macro", float(auc_macro)),
        ("num_samples", int(len(targets))),
        ("num_classes", num_classes),
        ("class_names", class_names),
        ("per_class", {}),
    ])
    for i, name in enumerate(class_names):
        metrics_dict["per_class"][name] = {
            "accuracy": float(cm[i, i] / cm[i, :].sum()) if cm[i, :].sum() > 0 else 0,
            "f1": float(f1_per[i]),
            "precision": float(precision_per[i]),
            "recall": float(recall_per[i]),
            "sensitivity": float(sensitivity[i]),
            "specificity": float(specificity[i]),
            "auc": float(auc_per[i]),
            "support": int(cm[i, :].sum()),
        }
    metrics_dict["confusion_matrix"] = cm.tolist()

    json_path = os.path.join(output_dir, "test_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"\n  Metrics saved: {json_path}")

    # ── Save classification report ──
    report = classification_report(targets, preds, target_names=class_names, digits=4)
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Report saved: {report_path}")

    # ── Plot confusion matrix ──
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"Confusion Matrix (Acc={acc*100:.2f}%)", fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"  CM plot saved: {cm_path}")

    # ── Plot normalized confusion matrix ──
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    # Annotation: show both percentage and count in each cell
    annot_labels = np.empty_like(cm, dtype=object)
    for i in range(num_classes):
        for j in range(num_classes):
            annot_labels[i, j] = f"{cm_norm[i, j]:.1%}\n({cm[i, j]})"

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    sns.heatmap(
        cm_norm, annot=annot_labels, fmt="", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
        vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"Normalized Confusion Matrix (%) — Acc={acc*100:.2f}%", fontsize=13)
    plt.tight_layout()
    cm_norm_path = os.path.join(output_dir, "confusion_matrix_normalized.png")
    plt.savefig(cm_norm_path, dpi=150)
    plt.close()
    print(f"  CM normalized saved: {cm_norm_path}")

    # ── Plot ROC curves ──
    try:
        from sklearn.metrics import roc_curve, auc
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
        from sklearn.preprocessing import label_binarize
        if num_classes == 2:
            targets_bin = np.zeros((len(targets), 2))
            targets_bin[:, 0] = 1.0 - np.array(targets)
            targets_bin[:, 1] = np.array(targets)
        else:
            targets_bin = label_binarize(targets, classes=range(num_classes))

        for i, name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(targets_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            color = colors[i % len(colors)]
            ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves (One-vs-Rest)", fontsize=13)
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        roc_path = os.path.join(output_dir, "roc_curves.png")
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f"  ROC curves saved: {roc_path}")
    except Exception as e:
        print(f"  [WARN] ROC plot failed: {e}")

    # ── Save per-class metrics as CSV ──
    csv_path = os.path.join(output_dir, "per_class_metrics.csv")
    with open(csv_path, "w") as f:
        f.write("class,accuracy,f1,precision,recall,sensitivity,specificity,auc,support\n")
        for i, name in enumerate(class_names):
            cls_acc = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
            f.write(
                f"{name},{cls_acc:.4f},{f1_per[i]:.4f},{precision_per[i]:.4f},"
                f"{recall_per[i]:.4f},{sensitivity[i]:.4f},{specificity[i]:.4f},"
                f"{auc_per[i]:.4f},{int(cm[i,:].sum())}\n"
            )
        # Macro row
        f.write(
            f"MACRO,{acc:.4f},{f1_macro:.4f},{precision_macro:.4f},"
            f"{recall_macro:.4f},{np.mean(sensitivity):.4f},{np.mean(specificity):.4f},"
            f"{auc_macro:.4f},{int(len(targets))}\n"
        )
    print(f"  CSV saved: {csv_path}")

    return metrics_dict


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on test set")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--preprocess-root", required=True)
    parser.add_argument("--scan-splits-json", required=True)
    parser.add_argument("--preprocess-tissue", default="gm")
    parser.add_argument("--view-names", default="axial,oblique_coronal,sagittal")
    parser.add_argument("--model", default="", help="Model name override (e.g. mamba2vision_T2)")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--class-names", default="CN,EMCI,LMCI,AD")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="../output/train/test/4class_htfv")
    args = parser.parse_args()

    class_names = args.class_names.split(",")
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading model from: {args.checkpoint}")
    model, ckpt_args = load_model(args.checkpoint, device=device, model_name_override=args.model, num_classes_override=args.num_classes)
    # Print model info
    if hasattr(model, "slices_per_view"):
        print(f"  Model loaded (HTFV). slices_per_view={model.slices_per_view}")
    else:
        print(f"  Model loaded ({type(model).__name__})")

    print(f"\nBuilding test dataloader...")
    loader, test_scans = build_test_loader(args, ckpt_args)
    print(f"  Dataloader ready: {len(loader)} batches")

    print(f"\nRunning inference...")
    targets, preds, probs = run_inference(model, loader, device, args.num_classes)
    print(f"  Inference done: {len(targets)} samples")

    print(f"\nComputing metrics...")
    compute_metrics(targets, preds, probs, class_names, args.output_dir)

    print(f"\n{'=' * 70}")
    print(f"All results saved to: {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
