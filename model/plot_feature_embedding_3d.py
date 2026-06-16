#!/usr/bin/env python3
"""
3D feature-space visualization for HTFV (scan-level) checkpoints.

Extracts penultimate embeddings via model.forward_features(), reduces to 3D
with PCA (+ optional t-SNE / UMAP), and saves a colored scatter plot (one point
per scan, color = ground-truth class).

Usage (AIBL 3-class, one fold):
  python mamba2vision/plot_feature_embedding_3d.py \\
    --checkpoint ../output/train/kfold5_aibl/fold4/3class_htfv/.../model_best.pth.tar \\
    --preprocess-root ./aibl/preprocess \\
    --scan-splits-json ./aibl/preprocess/kfold5/fold_4.json \\
    --num-classes 3 \\
    --class-names CN,MCI,AD \\
    --split val \\
    --triview \\
    --view-names axial,oblique_coronal,sagittal \\
    --method tsne

Usage (ADNI 4-class hold-out test — nicer separation for papers):
  python mamba2vision/plot_feature_embedding_3d.py \\
    --checkpoint <4class_htfv_model_best.pth.tar> \\
    --preprocess-root ./adni2/preprocess,./adni3/preprocess \\
    --scan-splits-json ./adni123/preprocess/scan_splits_4class_adni123_70_15_15_lastcn_emci_lmci_ad.json \\
    --num-classes 4 \\
    --class-names CN,EMCI,LMCI,AD \\
    --split test \\
    --triview \\
    --view-names axial,oblique_coronal_hippo,sagittal
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_metrics import build_htfv_loader, load_model_from_ckpt  # noqa: E402

DEFAULT_COLORS = {
    "CN": "#2196F3",
    "EMCI": "#4CAF50",
    "LMCI": "#FF9800",
    "MCI": "#FF9800",
    "AD": "#F44336",
}


@torch.no_grad()
def extract_htfv_features(model, loader, device: str):
    """Return (features [N,D], labels [N], preds [N])."""
    model.eval()
    feat_chunks, label_chunks, pred_chunks = [], [], []

    from tqdm import tqdm

    for inputs, targets in tqdm(loader, desc="Extracting features", ncols=80):
        inputs = inputs.to(device, non_blocking=True)
        feats = model.forward_features(inputs)
        logits = model.head(feats)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        preds = logits.argmax(dim=1).cpu().numpy()
        feat_chunks.append(feats.float().cpu().numpy())
        label_chunks.append(targets.numpy())
        pred_chunks.append(preds)

    features = np.vstack(feat_chunks)
    labels = np.concatenate(label_chunks).astype(int)
    preds = np.concatenate(pred_chunks).astype(int)
    return features, labels, preds


def reduce_to_3d(
    features: np.ndarray,
    method: str = "tsne",
    seed: int = 42,
    pca_dims: int = 50,
    perplexity: float = 30.0,
) -> np.ndarray:
    n_samples, n_features = features.shape
    if n_samples < 3:
        raise ValueError(f"Need at least 3 samples for 3D embedding, got {n_samples}")

    scaled = StandardScaler().fit_transform(features)
    n_pca = min(pca_dims, n_samples - 1, n_features)
    if n_pca < n_features and n_pca >= 2:
        scaled = PCA(n_components=n_pca, random_state=seed).fit_transform(scaled)

    method = method.lower()
    if method == "pca":
        n_comp = min(3, scaled.shape[1], n_samples)
        return PCA(n_components=n_comp, random_state=seed).fit_transform(scaled)

    if method == "umap":
        try:
            import umap
        except ImportError as exc:
            raise ImportError(
                "umap-learn is not installed. Use --method tsne or pip install umap-learn"
            ) from exc
        n_neighbors = max(2, min(15, n_samples - 1))
        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="euclidean",
            random_state=seed,
        )
        return reducer.fit_transform(scaled)

    # default: t-SNE
    perp = float(perplexity)
    perp = max(5.0, min(perp, (n_samples - 1) / 3.0))
    tsne = TSNE(
        n_components=3,
        perplexity=perp,
        init="pca",
        learning_rate="auto",
        random_state=seed,
        max_iter=1000,
    )
    return tsne.fit_transform(scaled)


def plot_embedding_3d(
    coords: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    output_path: str,
    title: str,
    acc: float | None = None,
    point_size: float = 36.0,
    alpha: float = 0.85,
):
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    for cls_idx, name in enumerate(class_names):
        mask = labels == cls_idx
        if not np.any(mask):
            continue
        color = DEFAULT_COLORS.get(name, plt.cm.tab10(cls_idx % 10))
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            coords[mask, 2],
            c=color,
            label=f"{name} (n={mask.sum()})",
            s=point_size,
            alpha=alpha,
            edgecolors="white",
            linewidths=0.4,
            depthshade=True,
        )

    ax.set_xlabel("Dim 1", labelpad=8)
    ax.set_ylabel("Dim 2", labelpad=8)
    ax.set_zlabel("Dim 3", labelpad=8)
    subtitle = f"Accuracy={acc:.2f}%" if acc is not None else ""
    ax.set_title(f"{title}\n{subtitle}".strip(), fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=9)
    ax.view_init(elev=22, azim=-58)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def save_embedding_table(
    coords: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    scan_ids: list[str],
    class_names: list[str],
    output_path: str,
):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["scan_id", "label", "label_name", "pred", "pred_name", "correct", "x", "y", "z"]
        )
        for i in range(len(labels)):
            li, pi = int(labels[i]), int(preds[i])
            writer.writerow(
                [
                    scan_ids[i] if i < len(scan_ids) else f"sample_{i}",
                    li,
                    class_names[li] if li < len(class_names) else li,
                    pi,
                    class_names[pi] if pi < len(class_names) else pi,
                    int(li == pi),
                    f"{coords[i, 0]:.6f}",
                    f"{coords[i, 1]:.6f}",
                    f"{coords[i, 2]:.6f}",
                ]
            )
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="3D t-SNE/UMAP/PCA embedding plot for HTFV")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--preprocess-root", required=True)
    parser.add_argument("--scan-splits-json", required=True)
    parser.add_argument("--preprocess-tissue", default="gm")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--class-names", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--view-names", default="axial,oblique_coronal,sagittal")
    parser.add_argument("--triview", action="store_true", help="HTFV scan-level model (required)")
    parser.add_argument("--binary-task", default="")
    parser.add_argument("--htfv-batch-size", type=int, default=8)
    parser.add_argument("-j", "--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--method", default="tsne", choices=["tsne", "umap", "pca"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity")
    parser.add_argument("--pca-dims", type=int, default=50, help="PCA pre-reduction before t-SNE/UMAP")
    parser.add_argument("--output-dir", default="", help="Default: <checkpoint_dir>/val/embeddings")
    parser.add_argument("--title", default="HTFV feature embedding (3D)")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.class_names.split(",") if c.strip()]
    view_names = [v.strip() for v in args.view_names.split(",") if v.strip()]
    device = args.device

    ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    out_dir = args.output_dir or os.path.join(ckpt_dir, "val", "embeddings")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading: {args.checkpoint}")
    model, ckpt_args, model_name = load_model_from_ckpt(args.checkpoint, device)
    print(f"  model={model_name}, classes={class_names}")

    if not args.triview and not hasattr(model, "fea_axial"):
        print("[ERROR] This script currently supports HTFV scan-level models only (--triview).")
        sys.exit(1)

    loader, dataset = build_htfv_loader(args, ckpt_args, view_names)
    scan_ids = [scan_key for scan_key, _ in dataset.samples]
    print(f"  scans: {len(dataset)} ({args.split}), batch_size={args.htfv_batch_size}")

    features, labels, preds = extract_htfv_features(model, loader, device)
    acc = 100.0 * float(np.mean(labels == preds)) if len(labels) else 0.0
    print(f"  feature dim={features.shape[1]}, accuracy={acc:.2f}%")

    np.save(os.path.join(out_dir, "features.npy"), features)
    np.save(os.path.join(out_dir, "labels.npy"), labels)
    np.save(os.path.join(out_dir, "preds.npy"), preds)
    print(f"  Saved raw arrays under {out_dir}")

    coords = reduce_to_3d(
        features,
        method=args.method,
        seed=args.seed,
        pca_dims=args.pca_dims,
        perplexity=args.perplexity,
    )
    np.save(os.path.join(out_dir, f"embedding_3d_{args.method}.npy"), coords)

    png_path = os.path.join(out_dir, f"feature_embedding_3d_{args.method}.png")
    plot_embedding_3d(
        coords,
        labels,
        class_names,
        png_path,
        title=f"{args.title} ({args.method.upper()})",
        acc=acc,
    )

    pdf_path = os.path.join(out_dir, f"feature_embedding_3d_{args.method}.pdf")
    plot_embedding_3d(
        coords,
        labels,
        class_names,
        pdf_path,
        title=f"{args.title} ({args.method.upper()})",
        acc=acc,
    )

    csv_path = os.path.join(out_dir, f"embedding_3d_{args.method}.csv")
    save_embedding_table(coords, labels, preds, scan_ids, class_names, csv_path)
    print("Done.")


if __name__ == "__main__":
    main()
