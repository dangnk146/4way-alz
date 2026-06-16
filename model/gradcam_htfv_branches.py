#!/usr/bin/env python3
"""
GradCAM trên từng nhánh HTFV + slice importance weighting.

Cho mỗi bệnh nhân (scan):
  - 3 views × 20 slices = 60 ảnh GradCAM
  - Kích thước mỗi ảnh GradCAM được scale theo learned slice weight
    (slice quan trọng → ảnh lớn hơn, slice ít quan trọng → ảnh nhỏ hơn)
  - Output: 1 figure tổng hợp cho mỗi bệnh nhân

Usage:
  python mamba2vision/gradcam_htfv_branches.py \
    --checkpoint ../output/train/4class_htfv_gm_frozen/20260603-014122-htfv_mamba2_vision_t2-224/checkpoint-4.pth.tar \
    --preprocess-root ./adni1/preprocess,./adni2/preprocess,./adni3/preprocess \
    --scan-splits-json ./adni123/preprocess/scan_splits_4class_adni123_70_15_15_lastcn_emci_lmci_ad.json \
    --preprocess-tissue gm \
    --view-names axial,oblique_coronal,sagittal \
    --num-classes 4 \
    --class-names CN,EMCI,LMCI,AD \
    --scan-ids "002_S_0413_2013-05-10_07_21_47.0_I371991,003_S_1059_2012-03-09_08_41_12.0_I289888,006_S_4192_2012-03-08_14_28_21.0_I289591" \
    --output-dir ../output/train/test/4class_htfv_gradcam
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: F401
from models import create_model


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_model(checkpoint_path: str, device: str = "cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get("args", None)

    model_name = "htfv_mamba2_vision_t2"
    if args and hasattr(args, "model"):
        model_name = args.model

    model_kwargs = {"num_classes": 4}
    if args:
        if hasattr(args, "num_classes") and args.num_classes:
            model_kwargs["num_classes"] = args.num_classes

    state_dict = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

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


# ══════════════════════════════════════════════════════════════════════════════
# SLICE IMPORTANCE WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

def extract_slice_weights(model) -> dict:
    """Extract learned aggregation weights from SliceMamba2FEA."""
    results = {}
    view_keys = ["axial", "oblique_coronal", "sagittal"]
    fea_modules = [model.fea_axial, model.fea_coronal, model.fea_sagittal]

    for key, fea in zip(view_keys, fea_modules):
        if hasattr(fea, "agg_weight"):
            raw_w = fea.agg_weight.detach().cpu()
            w = torch.softmax(raw_w, dim=0).numpy()
            results[key] = w
        else:
            # Uniform if no learned weights
            S = model.slices_per_view
            results[key] = np.ones(S) / S
    return results


# ══════════════════════════════════════════════════════════════════════════════
# GRAD-CAM PER BRANCH (using pytorch-grad-cam)
# ══════════════════════════════════════════════════════════════════════════════


def compute_gradcam_simple(model, input_tensor, target_class, device, single_models=None):
    """
    Compute GradCAM per slice per view.
    
    If single_models provided, use them directly (correct gradients).
    Otherwise fallback to HTFV encoder wrapper (less accurate for coronal/sagittal).
    
    Returns: (all_cams, pred_class, probs, branch_preds)
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model.eval()
    view_keys = ["axial", "oblique_coronal", "sagittal"]
    encoder_names = ["encoder_axial", "encoder_coronal", "encoder_sagittal"]
    slices_per_view = model.slices_per_view

    # Get prediction from full HTFV model
    with torch.no_grad():
        input_tensor = input_tensor.to(device)
        logits = model(input_tensor)
        pred_class = logits.argmax(dim=1).item()
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    if target_class is None:
        target_class = pred_class

    # Parse input to get per-view slices
    xa, xo, xs = model._parse_input(input_tensor)
    views_data = {"axial": xa, "oblique_coronal": xo, "sagittal": xs}

    all_cams = {}
    branch_preds = {}

    for view_key, enc_name in zip(view_keys, encoder_names):
        x_view = views_data[view_key]  # (1, S, C, H, W)
        S = x_view.shape[1]

        # Use single-view model if available (correct GradCAM)
        if single_models and view_key in single_models:
            single_m = single_models[view_key]
            single_m.eval()
            target_layers = [single_m.norm]  # MambaVision.norm = BatchNorm2d

            # Branch prediction
            with torch.no_grad():
                b, s, c, h, w = x_view.shape
                all_slices = x_view.reshape(b * s, c, h, w)
                branch_logits = single_m(all_slices)
                branch_avg = branch_logits.mean(dim=0)
                branch_preds[view_key] = branch_avg.argmax().item()

            # Enable gradients
            orig_grad_states = {}
            for pname, p in single_m.named_parameters():
                orig_grad_states[pname] = p.requires_grad
                p.requires_grad_(True)

            targets = [ClassifierOutputTarget(target_class)]
            try:
                cam = GradCAM(model=single_m, target_layers=target_layers)
                cams = []
                for s_idx in range(S):
                    single = x_view[:, s_idx]  # (1, C, H, W)
                    grayscale_cam = cam(input_tensor=single, targets=targets)
                    cams.append(grayscale_cam[0])
                del cam
            except Exception as e:
                print(f"    [WARN] GradCAM failed for {view_key}: {e}")
                cams = [np.zeros((224, 224))] * S
            finally:
                for pname, p in single_m.named_parameters():
                    p.requires_grad_(orig_grad_states[pname])

        else:
            # Fallback: use HTFV encoder with wrapper (less accurate)
            encoder = getattr(model, enc_name)
            target_layers = [encoder.backbone.norm]

            class SingleSliceModel(nn.Module):
                def __init__(self, enc, head, feat_dim):
                    super().__init__()
                    self.enc = enc
                    self.head = head

                def forward(self, x):
                    fmap = self.enc.forward_stage4(x)
                    vec = torch.flatten(F.adaptive_avg_pool2d(fmap, 1), 1)
                    h = torch.cat([vec, vec, vec], dim=1)
                    return self.head(h)

            wrapper = SingleSliceModel(encoder, model.head, encoder.feature_dim)
            wrapper.eval().to(device)

            with torch.no_grad():
                b, s, c, h, w = x_view.shape
                all_slices = x_view.reshape(b * s, c, h, w)
                branch_logits = wrapper(all_slices)
                branch_avg = branch_logits.mean(dim=0)
                branch_preds[view_key] = branch_avg.argmax().item()

            orig_grad_states = {}
            for pname, p in encoder.named_parameters():
                orig_grad_states[pname] = p.requires_grad
                p.requires_grad_(True)

            targets = [ClassifierOutputTarget(target_class)]
            try:
                cam = GradCAM(model=wrapper, target_layers=target_layers)
                cams = []
                for s_idx in range(S):
                    single = x_view[:, s_idx]
                    grayscale_cam = cam(input_tensor=single, targets=targets)
                    cams.append(grayscale_cam[0])
                del cam
            except Exception as e:
                print(f"    [WARN] GradCAM failed for {view_key}: {e}")
                cams = [np.zeros((224, 224))] * S
            finally:
                for pname, p in encoder.named_parameters():
                    p.requires_grad_(orig_grad_states[pname])

        while len(cams) < slices_per_view:
            cams.append(np.zeros((224, 224)))
        all_cams[view_key] = cams

    return all_cams, pred_class, probs, branch_preds


def predict_per_slice_with_single_models(
    single_models: dict,
    raw_images: dict,
    transform,
    device: str,
) -> dict:
    """
    Dùng pretrained mamba2vision_T2 (single-view models) để predict từng slice.
    
    single_models: {view_key: loaded_model}
    Returns: {view_key: list of predicted class index per slice}
    """
    per_slice_preds = {}
    for view_key, single_model in single_models.items():
        single_model.eval()
        imgs = raw_images[view_key]
        preds = []
        with torch.no_grad():
            for img in imgs:
                # img is PIL Image (224×224)
                tensor = transform(img).unsqueeze(0).to(device)
                logits = single_model(tensor)
                pred = logits.argmax(dim=1).item()
                preds.append(pred)
        per_slice_preds[view_key] = preds
    return per_slice_preds


# ══════════════════════════════════════════════════════════════════════════════
# LOAD SCAN IMAGES
# ══════════════════════════════════════════════════════════════════════════════

PREPROCESS_VIEW_DIRS = {
    "axial": "axial",
    "oblique_coronal": "oblique_coronal",
    "oblique_coronal_30": "oblique_coronal_30",
    "sagittal": "sagittalAD",
    "coronal": "coronal",
}


def find_scan_dir(scan_id: str, preprocess_roots: list) -> str:
    """Find the raw scan directory across multiple roots.
    
    scan_id format: "adni1/raw/002_S_0413_..." or just "002_S_0413_..."
    preprocess_roots: ["./adni1/preprocess", "./adni2/preprocess", ...]
    """
    # If scan_id contains the root prefix (e.g. "adni1/raw/...")
    # Try direct path construction
    for root in preprocess_roots:
        # root = "./adni1/preprocess", scan_id = "adni1/raw/002_S_..."
        # → base = "./adni1/preprocess/../adni1/raw/002_S_..." won't work
        # Instead: root's parent + scan_id
        base_dir = os.path.dirname(root)  # "./adni1/preprocess" → "./adni1"
        # scan_id = "adni1/raw/..." → need to go up one more
        parent = os.path.dirname(base_dir)  # "./adni1" → "."
        candidate = os.path.join(parent, scan_id)
        if os.path.isdir(candidate):
            return candidate

    # Also try: root + relative to "raw"
    for root in preprocess_roots:
        # scan_id might be just the scan folder name
        candidate = os.path.join(root, "raw", scan_id)
        if os.path.isdir(candidate):
            return candidate
        # Or scan_id = "adni1/raw/XXX" and root = "./adni1/preprocess"
        # → try root/../<scan_id_without_prefix>
        parts = scan_id.split("/")
        if len(parts) >= 3 and parts[1] == "raw":
            scan_folder = "/".join(parts[2:])
            candidate = os.path.join(root, "raw", scan_folder)
            if os.path.isdir(candidate):
                return candidate

    return ""


def load_scan_slices(scan_dir: str, view_names: list, tissue: str,
                     num_slices: int, transform) -> tuple:
    """
    Load all slices for a scan, return tensor (1, 3, S, C, H, W) and raw images.
    Also returns raw PIL images for display.
    """
    all_tensors = []
    all_raw_images = {}

    for view_name in view_names:
        view_subdir = PREPROCESS_VIEW_DIRS.get(view_name, view_name)
        view_path = os.path.join(scan_dir, view_subdir)

        tensors = []
        raw_imgs = []
        for s_idx in range(num_slices):
            if tissue == "gm":
                fname = f"{s_idx:02d}_gm.png"
            elif tissue == "wm":
                fname = f"{s_idx:02d}_wm.png"
            elif tissue == "csf":
                fname = f"{s_idx:02d}_csf.png"
            else:
                fname = f"{s_idx:02d}.png"

            img_path = os.path.join(view_path, fname)
            if os.path.isfile(img_path):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (224, 224), (0, 0, 0))

            raw_imgs.append(img.resize((224, 224), Image.BICUBIC))
            if transform:
                tensors.append(transform(img))
            else:
                arr = np.array(img.resize((224, 224))).astype(np.float32) / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

        all_tensors.append(torch.stack(tensors, dim=0))  # (S, C, H, W)
        all_raw_images[view_name] = raw_imgs

    # Stack to (1, 3, S, C, H, W)
    input_tensor = torch.stack(all_tensors, dim=0).unsqueeze(0)  # (1, 3, S, C, H, W)
    return input_tensor, all_raw_images


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def create_weighted_gradcam_figure(
    scan_id: str,
    raw_images: dict,
    gradcam_maps: dict,
    slice_weights: dict,
    pred_class: int,
    true_class: int,
    probs: np.ndarray,
    class_names: list,
    output_path: str,
    branch_preds: dict = None,
    per_slice_preds: dict = None,
):
    """
    Create figure: 3 views × (2 rows of 10 slices) = 6 rows × 10 cols.
    Each view occupies 2 rows (slices 0-9, then 10-19).
    Tight layout, square-ish.
    """
    view_names = ["axial", "oblique_coronal", "sagittal"]
    view_labels = {"axial": "AXIAL", "oblique_coronal": "CORONAL", "sagittal": "SAGITTAL"}
    view_colors = {"axial": "#2196F3", "oblique_coronal": "#4CAF50", "sagittal": "#FF9800"}
    S = len(raw_images[view_names[0]])
    cols = 10
    rows_per_view = 2  # 20 slices / 10 per row = 2 rows per view
    total_rows = 3 * rows_per_view  # 6 rows

    # Compute scale factors: map weights to [0.5, 1.0] for column width
    scales = {}
    for vn in view_names:
        w = slice_weights[vn]
        w_min, w_max = w.min(), w.max()
        if w_max - w_min > 1e-8:
            norm_w = 0.5 + 0.5 * (w - w_min) / (w_max - w_min)
        else:
            norm_w = np.ones_like(w) * 0.75
        scales[vn] = norm_w

    # Column widths based on slice weights (use max across views for each col position)
    # Row 0,2,4: slices 0-9; Row 1,3,5: slices 10-19
    col_widths_row0 = []  # slices 0-9
    col_widths_row1 = []  # slices 10-19
    for col in range(cols):
        # For slices 0-9
        s_idx = col
        max_scale = max(scales[vn][s_idx] for vn in view_names)
        col_widths_row0.append(max_scale)
        # For slices 10-19
        s_idx = col + cols
        if s_idx < S:
            max_scale = max(scales[vn][s_idx] for vn in view_names)
        else:
            max_scale = 0.5
        col_widths_row1.append(max_scale)

    # Use average of both rows for simplicity (same grid for all)
    col_widths = [(col_widths_row0[i] + col_widths_row1[i]) / 2 for i in range(cols)]

    import matplotlib.gridspec as gridspec

    fig_width = 22
    fig_height = 14
    fig = plt.figure(figsize=(fig_width, fig_height))

    gs = gridspec.GridSpec(
        total_rows, cols,
        width_ratios=col_widths,
        hspace=0.06,
        wspace=0.03,
        figure=fig,
        left=0.04, right=0.90, top=0.92, bottom=0.02,
    )

    for view_idx, view_name in enumerate(view_names):
        cams = gradcam_maps[view_name]
        imgs = raw_images[view_name]
        w = slice_weights[view_name]

        for s_idx in range(min(S, len(cams))):
            row = view_idx * rows_per_view + s_idx // cols
            col = s_idx % cols
            ax = fig.add_subplot(gs[row, col])

            img_arr = np.array(imgs[s_idx]).astype(np.float32) / 255.0
            cam = cams[s_idx]

            # Use pytorch_grad_cam's show_cam_on_image for proper overlay
            try:
                from pytorch_grad_cam.utils.image import show_cam_on_image
                cam_image = show_cam_on_image(img_arr, cam, use_rgb=True)
                ax.imshow(cam_image)
            except ImportError:
                ax.imshow(img_arr)
                ax.imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)

            # Border: green if this slice predicted correctly, red if wrong
            if per_slice_preds and view_name in per_slice_preds and true_class >= 0:
                slice_pred = per_slice_preds[view_name][s_idx] if s_idx < len(per_slice_preds[view_name]) else -1
                border_color = "#4CAF50" if slice_pred == true_class else "#F44336"
            elif branch_preds and true_class >= 0:
                branch_pred = branch_preds.get(view_name, -1)
                border_color = "#4CAF50" if branch_pred == true_class else "#F44336"
            else:
                border_color = "#888888"
            border_width = 1.0 + 2.0 * scales[view_name][s_idx]
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(border_width)

            ax.set_xticks([])
            ax.set_yticks([])

        # View label using fig.text
        y_pos = 1.0 - (view_idx + 0.5) / 3.0
        if branch_preds and true_class >= 0:
            bp = branch_preds.get(view_name, -1)
            bp_name = class_names[bp] if 0 <= bp < len(class_names) else "?"
            bp_correct = bp == true_class
            label_color = "#4CAF50" if bp_correct else "#F44336"
            label_text = f"{view_labels[view_name]}\n→{bp_name} {'✓' if bp_correct else '✗'}"
        else:
            label_color = view_colors[view_name]
            label_text = view_labels[view_name]
        fig.text(
            0.01, y_pos,
            label_text,
            fontsize=9, fontweight="bold",
            color=label_color,
            va="center", ha="left",
            rotation=90,
        )

    # Title
    pred_name = class_names[pred_class]
    true_name = class_names[true_class] if true_class >= 0 else "?"
    prob_str = " | ".join(f"{class_names[i]}={probs[i]:.2f}" for i in range(len(class_names)))
    correct = "✓" if pred_class == true_class else "✗"

    fig.suptitle(
        f"{scan_id}\n"
        f"True: {true_name} | Pred: {pred_name} {correct} | [{prob_str}]",
        fontsize=10, fontweight="bold", y=0.97,
    )

    # Add colorbar on the right
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=0, vmax=1)
    sm = plt.cm.ScalarMappable(cmap="jet", norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.10, 0.015, 0.75])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("GradCAM intensity", fontsize=8)
    cbar.ax.tick_params(labelsize=6)

    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close()
    print(f"  Saved: {output_path}")


def create_summary_bar_figure(slice_weights: dict, output_path: str):
    """Bar chart showing slice importance weights per view."""
    view_names = ["axial", "oblique_coronal", "sagittal"]
    view_labels = {"axial": "Axial", "oblique_coronal": "Coronal", "sagittal": "Sagittal"}
    colors = {"axial": "#2196F3", "oblique_coronal": "#4CAF50", "sagittal": "#FF9800"}

    fig, axes = plt.subplots(1, 3, figsize=(18, 4), sharey=True)
    for ax, vn in zip(axes, view_names):
        w = slice_weights[vn]
        S = len(w)
        x = np.arange(S)
        bars = ax.bar(x, w, color=colors[vn], alpha=0.8, edgecolor="white", linewidth=0.5)

        # Highlight top-5
        top5 = np.argsort(w)[-5:]
        for idx in top5:
            bars[idx].set_edgecolor("red")
            bars[idx].set_linewidth(2)
            ax.annotate(f"{w[idx]:.3f}", xy=(idx, w[idx]), xytext=(0, 3),
                       textcoords="offset points", ha="center", fontsize=6, color="red")

        ax.set_xlabel("Slice Index")
        ax.set_ylabel("Weight" if ax == axes[0] else "")
        ax.set_title(f"{view_labels[vn]} View", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in x], fontsize=6)
        ax.axhline(y=1.0/S, color="gray", ls="--", alpha=0.5, label=f"uniform={1/S:.4f}")
        ax.legend(fontsize=8)

    fig.suptitle("Learned Slice Aggregation Weights (SliceMamba2FEA)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="GradCAM on HTFV branches with slice importance")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--preprocess-root", required=True, help="Comma-separated roots")
    parser.add_argument("--scan-splits-json", required=True)
    parser.add_argument("--preprocess-tissue", default="gm")
    parser.add_argument("--view-names", default="axial,oblique_coronal,sagittal")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--class-names", default="CN,EMCI,LMCI,AD")
    parser.add_argument("--scan-ids", default="",
                        help="Comma-separated scan IDs to analyze. If empty, picks 3 from test set.")
    parser.add_argument("--num-samples", type=int, default=3,
                        help="Number of samples if --scan-ids not provided")
    parser.add_argument("--output-dir", default="../output/train/test/4class_htfv_gradcam")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--axial-ckpt", default="",
                        help="Pretrained mamba2vision_T2 checkpoint for axial single-view")
    parser.add_argument("--oblique-ckpt", default="",
                        help="Pretrained mamba2vision_T2 checkpoint for oblique_coronal single-view")
    parser.add_argument("--sagittal-ckpt", default="",
                        help="Pretrained mamba2vision_T2 checkpoint for sagittal single-view")
    args = parser.parse_args()

    class_names = args.class_names.split(",")
    view_names = args.view_names.split(",")
    roots = [r.strip() for r in args.preprocess_root.split(",")]
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load model ──
    print(f"Loading model: {args.checkpoint}")
    model, ckpt_args = load_model(args.checkpoint, device=device)
    slices_per_view = model.slices_per_view
    print(f"  slices_per_view={slices_per_view}")

    # ── Extract slice weights ──
    print("\nExtracting learned slice weights...")
    slice_weights = extract_slice_weights(model)
    for vn, w in slice_weights.items():
        top3 = np.argsort(w)[-3:][::-1]
        display_name = {"axial": "axial", "oblique_coronal": "coronal", "sagittal": "sagittal"}.get(vn, vn)
        print(f"  {display_name:>10}: top-3 = slices {top3.tolist()} (w={w[top3[0]]:.4f}, {w[top3[1]]:.4f}, {w[top3[2]]:.4f})")

    create_summary_bar_figure(slice_weights, os.path.join(args.output_dir, "00_slice_weights.png"))

    # ── Load single-view models for per-slice prediction ──
    single_models = {}
    single_ckpts = {
        "axial": args.axial_ckpt,
        "oblique_coronal": args.oblique_ckpt,
        "sagittal": args.sagittal_ckpt,
    }
    for vk, ckpt_path in single_ckpts.items():
        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"  Loading single-view model for {vk}: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state = ckpt.get("state_dict", ckpt.get("model", ckpt))
            if any(k.startswith("module.") for k in state):
                state = {k.replace("module.", ""): v for k, v in state.items()}
            # Detect num_classes from head weight
            head_key = "head.weight"
            nc = state[head_key].shape[0] if head_key in state else args.num_classes
            single_m = create_model("mamba2vision_T2", num_classes=nc, in_chans=3)
            single_m.load_state_dict(state, strict=False)
            single_m.eval().to(device)
            single_models[vk] = single_m

    has_single_models = len(single_models) > 0
    if has_single_models:
        print(f"  Single-view models loaded: {list(single_models.keys())}")
    else:
        print("  No single-view checkpoints provided. Border = branch-level prediction.")

    # ── Determine scan IDs ──
    with open(args.scan_splits_json, "r") as f:
        splits = json.load(f)

    if args.scan_ids:
        scan_ids = [s.strip() for s in args.scan_ids.split(",") if s.strip()]
    else:
        test_scans = splits.get("test", splits.get("val", []))
        # Pick diverse samples
        import random
        random.seed(42)
        scan_ids = random.sample(test_scans, min(args.num_samples, len(test_scans)))

    print(f"\nScans to analyze: {scan_ids}")

    # ── Get labels from preprocessing_log ──
    label_map = {}
    for root in roots:
        log_path = os.path.join(root, "preprocessing_log.csv")
        if os.path.isfile(log_path):
            import csv
            # Determine root prefix (e.g. "adni1") from path
            # root = "./adni1/preprocess" → parent basename = "adni1"
            root_prefix = os.path.basename(os.path.dirname(os.path.abspath(root)))
            with open(log_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    scan_id_raw = row.get("ScanID", "")  # e.g. "raw/002_S_0413_..."
                    label = row.get("Label", "")
                    if scan_id_raw and label:
                        # Store as "adni1/raw/002_S_..." to match splits JSON format
                        full_key = f"{root_prefix}/{scan_id_raw}"
                        label_map[full_key] = label

    # ── Build transform ──
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # ── Process each scan ──
    for scan_idx, scan_id in enumerate(scan_ids):
        print(f"\n{'='*60}")
        print(f"[{scan_idx+1}/{len(scan_ids)}] Processing: {scan_id}")

        scan_dir = find_scan_dir(scan_id, roots)
        if not scan_dir:
            print(f"  [ERROR] Scan not found in any root!")
            continue

        # Load slices
        input_tensor, raw_images = load_scan_slices(
            scan_dir, view_names, args.preprocess_tissue, slices_per_view, transform
        )
        input_tensor = input_tensor.to(device)

        # Get true label
        true_label = label_map.get(scan_id, "?")
        # Map clinical label to index
        # Handle multi-label mappings
        label_to_idx = {}
        for i, cn in enumerate(class_names):
            label_to_idx[cn.upper()] = i
        # Also handle MCI → might map to EMCI/LMCI
        true_class = label_to_idx.get(true_label.upper(), -1)

        # Compute GradCAM
        print(f"  Computing GradCAM (target=predicted class)...")
        gradcam_maps, pred_class, probs, branch_preds = compute_gradcam_simple(
            model, input_tensor, None, device, single_models=single_models if has_single_models else None
        )
        target_class = pred_class

        pred_name = class_names[pred_class]
        true_name = true_label
        correct = "✓" if pred_class == true_class else "✗"
        print(f"  True: {true_name} | Pred: {pred_name} {correct}")
        print(f"  Probs: {[f'{class_names[i]}={probs[i]:.3f}' for i in range(len(class_names))]}")
        print(f"  Branch preds: " + " | ".join(
            f"{k}→{class_names[v]}{'✓' if v==true_class else '✗'}"
            for k, v in branch_preds.items()
        ))

        # Per-slice predictions using single-view models
        per_slice_preds = None
        if has_single_models:
            per_slice_preds = predict_per_slice_with_single_models(
                single_models, raw_images, transform, device
            )
            # Print summary
            for vk, preds in per_slice_preds.items():
                n_correct = sum(1 for p in preds if p == true_class)
                print(f"    {vk}: {n_correct}/{len(preds)} slices correct")

        # Create visualization
        # Sanitize scan_id for filename (replace / with _)
        safe_scan_name = scan_id.replace("/", "_").replace("\\", "_")
        # Truncate if too long
        if len(safe_scan_name) > 60:
            safe_scan_name = safe_scan_name[:60]
        output_path = os.path.join(
            args.output_dir,
            f"{scan_idx+1:02d}_{safe_scan_name}_gradcam.png"
        )
        create_weighted_gradcam_figure(
            scan_id=scan_id,
            raw_images=raw_images,
            gradcam_maps=gradcam_maps,
            slice_weights=slice_weights,
            pred_class=pred_class,
            true_class=true_class,
            probs=probs,
            class_names=class_names,
            output_path=output_path,
            branch_preds=branch_preds,
            per_slice_preds=per_slice_preds,
        )

    print(f"\n{'='*60}")
    print(f"All outputs saved to: {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
