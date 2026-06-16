"""Train trực tiếp từ adni1/preprocess/raw — không cần export ImageFolder."""

from __future__ import annotations

import csv
import json
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest_triview_dataset import resolve_dataset_path

SPLIT_RATIOS = (0.70, 0.15, 0.15)
DEFAULT_FUSION_SLICE_INDICES = ",".join(str(i) for i in range(20))
CLINICAL_3 = ("CN", "MCI", "AD")
CLINICAL_4 = ("CN", "EMCI", "LMCI", "AD")
CLINICAL_5 = ("CN", "EMCI", "MCI", "LMCI", "AD")

# Binary tasks: label CSV map 1-1; không gộp EMCI/LMCI/MCI với nhau.
BINARY_CLASS_TASKS: Dict[str, Dict[str, Any]] = {
    "cn_mci": {
        "clinical_classes": ("CN", "MCI"),
        "label_filter": frozenset({"CN", "MCI"}),
        "class_map": {"CN": 0, "MCI": 1},
    },
    "cn_ad": {
        "clinical_classes": ("CN", "AD"),
        "label_filter": frozenset({"CN", "AD"}),
        "class_map": {"CN": 0, "AD": 1},
    },
    "mci_ad": {
        "clinical_classes": ("MCI", "AD"),
        "label_filter": frozenset({"MCI", "AD"}),
        "class_map": {"MCI": 0, "AD": 1},
    },
    "emci_lmci": {
        "clinical_classes": ("EMCI", "LMCI"),
        "label_filter": frozenset({"EMCI", "LMCI"}),
        "class_map": {"EMCI": 0, "LMCI": 1},
    },
}


def resolve_clinical_config(
    *,
    num_classes: int = 3,
    binary_task: str = "",
) -> Dict[str, Any]:
    """Resolve label filter + class_map for split JSON / training."""
    task = (binary_task or "").strip().lower()
    if task:
        if task not in BINARY_CLASS_TASKS:
            raise ValueError(
                f"Unknown binary_task {binary_task!r}; "
                f"choices: {sorted(BINARY_CLASS_TASKS)}"
            )
        spec = BINARY_CLASS_TASKS[task]
        clinical = spec["clinical_classes"]
        return {
            "binary_task": task,
            "clinical_classes": clinical,
            "num_classes": len(clinical),
            "label_filter": set(spec["label_filter"]),
            "class_map": dict(spec["class_map"]),
        }
    if int(num_classes) == 2:
        raise ValueError(
            "num_classes=2 / --class 2 requires --binary-task "
            "(cn_mci, cn_ad, or mci_ad), or a split JSON that includes class_map."
        )
    clinical = clinical_labels_for_num_classes(num_classes)
    return {
        "binary_task": "",
        "clinical_classes": clinical,
        "num_classes": len(clinical),
        "label_filter": set(clinical),
        "class_map": {name: i for i, name in enumerate(clinical)},
    }


def clinical_labels_for_num_classes(num_classes: int) -> Tuple[str, ...]:
    if int(num_classes) == 5:
        return CLINICAL_5
    if int(num_classes) == 4:
        return CLINICAL_4
    if int(num_classes) == 3:
        return CLINICAL_3
    if int(num_classes) == 2:
        raise ValueError(
            "num_classes=2 requires --binary-task (cn_mci, cn_ad, mci_ad, ...); "
            "use resolve_clinical_config(binary_task=...) instead."
        )
    raise ValueError(f"clinical num_classes must be 2, 3, 4, or 5, got {num_classes!r}")


def clinical_class_map(num_classes: int, binary_task: str = "") -> Dict[str, int]:
    return dict(
        resolve_clinical_config(num_classes=num_classes, binary_task=binary_task)["class_map"]
    )


_SCAN_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def cohort_id_from_preprocess_path(path: str) -> str:
    """.../adni1/preprocess -> adni1."""
    norm = os.path.normpath(path).replace("\\", "/").rstrip("/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) >= 2 and parts[-1].lower() == "preprocess":
        return parts[-2]
    return parts[-1] if parts else "cohort"


def parse_preprocess_roots(preprocess_root_arg: str) -> Dict[str, str]:
    """Một hoặc nhiều root, phân cách bởi dấu phẩy: adni1/preprocess,adni2/preprocess."""
    if not (preprocess_root_arg or "").strip():
        raise ValueError("preprocess_root is empty")
    roots: Dict[str, str] = {}
    for chunk in preprocess_root_arg.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        ab = resolve_dataset_path(chunk, kind="preprocess root")
        cid = cohort_id_from_preprocess_path(ab)
        if cid in roots:
            raise ValueError(f"Duplicate cohort id {cid!r} in --preprocess-root")
        roots[cid] = ab
    if not roots:
        raise ValueError("No preprocess roots parsed from --preprocess-root")
    return roots


def normalize_rel_scan_path(rel: str) -> str:
    rel = (rel or "").strip().replace("\\", "/")
    if not rel:
        return rel
    return rel if rel.startswith("raw/") else f"raw/{rel}"


def make_scan_key(cohort: str, rel: str, *, multi_cohort: bool) -> str:
    rel = normalize_rel_scan_path(rel)
    if multi_cohort and cohort:
        return f"{cohort}/{rel}"
    return rel


def parse_scan_key(scan_key: str, cohort_ids: Set[str]) -> Tuple[str, str]:
    """Return (cohort_id, rel_path starting with raw/). cohort '' = single-root legacy."""
    key = (scan_key or "").strip().replace("\\", "/")
    for cid in sorted(cohort_ids, key=len, reverse=True):
        prefix = f"{cid}/"
        if key.startswith(prefix):
            return cid, normalize_rel_scan_path(key[len(prefix):])
    return "", normalize_rel_scan_path(key)


def session_sort_key(scan_key: str, meta: Mapping[str, str]) -> str:
    for src in (scan_key, meta.get("rel_path", ""), meta.get("session", "")):
        m = _SCAN_DATE_RE.search(str(src))
        if m:
            return m.group(1)
    return str(scan_key)


def load_preprocessing_logs_for_roots(roots: Mapping[str, str]) -> Dict[str, Dict[str, str]]:
    """Merge logs; keys = scan_key (cohort/raw/... nếu nhiều cohort)."""
    multi = len(roots) > 1
    merged: Dict[str, Dict[str, str]] = {}
    for cohort, root in roots.items():
        log_path = os.path.join(root, "preprocessing_log.csv")
        index = load_preprocessing_log(log_path)
        for rel, meta in index.items():
            rel_n = normalize_rel_scan_path(rel)
            sk = make_scan_key(cohort, rel_n, multi_cohort=multi)
            entry = dict(meta)
            entry["cohort"] = cohort
            entry["rel_path"] = rel_n
            merged[sk] = entry
    return merged


def resolve_preprocess_roots(
    preprocess_root_arg: str,
    split_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """CLI roots; nếu split JSON có preprocess_roots thì merge/override."""
    roots = parse_preprocess_roots(preprocess_root_arg)
    meta_roots = (split_meta or {}).get("preprocess_roots")
    if isinstance(meta_roots, dict) and meta_roots:
        resolved: Dict[str, str] = {}
        for cid, p in meta_roots.items():
            resolved[str(cid)] = resolve_dataset_path(str(p), kind="preprocess root")
        return resolved
    return roots


def scan_abs_dir(roots: Mapping[str, str], scan_key: str) -> str:
    cohort, rel = parse_scan_key(scan_key, set(roots))
    if cohort:
        root = roots[cohort]
    else:
        root = next(iter(roots.values()))
    return os.path.join(root, rel)


def filter_last_cn_scan_keys(
    scan_keys: Sequence[str],
    manifest: Mapping[str, Mapping[str, str]],
) -> List[str]:
    """Mỗi subject CN: chỉ giữ scan có session mới nhất."""
    cn_by_subj: Dict[str, List[str]] = defaultdict(list)
    kept_other: List[str] = []
    for sk in scan_keys:
        meta = manifest.get(sk)
        if not meta:
            continue
        if (meta.get("label") or "").upper() == "CN":
            subj = (meta.get("subject_id") or "").strip() or sk
            cn_by_subj[subj].append(sk)
        else:
            kept_other.append(sk)
    kept_cn: List[str] = []
    for keys in cn_by_subj.values():
        kept_cn.append(max(keys, key=lambda k: session_sort_key(k, manifest[k])))
    return sorted(set(kept_other + kept_cn))


def balance_cn_with_first_scan(
    scan_keys: Sequence[str],
    manifest: Mapping[str, Mapping[str, str]],
    target_label: str = "EMCI",
) -> List[str]:
    """
    Cân bằng CN với target_label (mặc định EMCI) bằng cách thêm scan đầu tiên
    (earliest session) của các CN subjects đã có scan cuối (last_cn).

    Logic:
      1. Đếm số scan target_label (EMCI) trong scan_keys.
      2. Đếm số scan CN hiện tại.
      3. Nếu CN < EMCI: tìm thêm scan đầu tiên (earliest) của CN subjects
         cho đến khi CN == EMCI hoặc hết scan để thêm.

    Chỉ thêm scan đầu tiên (khác với scan cuối đã giữ) — không thêm scan giữa.
    """
    # Phân loại scan hiện tại
    cn_keys: List[str] = []
    target_keys: List[str] = []
    other_keys: List[str] = []
    for sk in scan_keys:
        meta = manifest.get(sk)
        if not meta:
            continue
        label = (meta.get("label") or "").upper()
        if label == "CN":
            cn_keys.append(sk)
        elif label == target_label.upper():
            target_keys.append(sk)
        else:
            other_keys.append(sk)

    n_target = len(target_keys)
    n_cn = len(cn_keys)

    if n_cn >= n_target:
        # CN đã >= EMCI, không cần thêm
        return list(scan_keys)

    deficit = n_target - n_cn

    # Tìm tất cả CN scans trong manifest (bao gồm cả những scan đã bị lọc bởi last_cn)
    cn_by_subj: Dict[str, List[str]] = defaultdict(list)
    for sk, meta in manifest.items():
        if (meta.get("label") or "").upper() == "CN":
            subj = (meta.get("subject_id") or "").strip() or sk
            cn_by_subj[subj].append(sk)

    # Tìm scan đầu tiên (earliest) cho mỗi CN subject mà chưa có trong scan_keys
    existing_set = set(scan_keys)
    candidates: List[str] = []
    for subj, keys in cn_by_subj.items():
        if len(keys) <= 1:
            continue  # Subject chỉ có 1 scan, đã được giữ
        # Sort by session date: earliest first
        sorted_keys = sorted(keys, key=lambda k: session_sort_key(k, manifest[k]))
        first_scan = sorted_keys[0]
        if first_scan not in existing_set:
            candidates.append(first_scan)

    # Thêm candidates cho đến khi đủ
    candidates.sort(key=lambda k: session_sort_key(k, manifest[k]))
    added = candidates[:deficit]

    result = sorted(set(list(scan_keys) + added))
    return result


def collect_scan_keys(
    roots: Mapping[str, str],
    labels: Set[str],
    *,
    last_cn: bool = False,
    balance_cn: str = "",
) -> List[str]:
    manifest = load_preprocessing_logs_for_roots(roots)
    multi = len(roots) > 1
    out: List[str] = []
    for sk, meta in sorted(manifest.items()):
        if meta["label"] not in labels:
            continue
        cohort, rel = parse_scan_key(sk, set(roots))
        root = roots[cohort] if cohort else next(iter(roots.values()))
        folder = rel[4:] if rel.startswith("raw/") else rel
        if os.path.isdir(os.path.join(root, "raw", folder)):
            out.append(sk)
    out = sorted(set(out))
    if last_cn:
        out = filter_last_cn_scan_keys(out, manifest)
    if balance_cn:
        out = balance_cn_with_first_scan(out, manifest, target_label=balance_cn)
    return out


def display_classes_from_map(
    class_to_idx: Dict[str, int],
    clinical_classes: Sequence[str] | None = None,
) -> List[str]:
    """One display label per model head index (EMCI/LMCI → same index as MCI)."""
    if clinical_classes:
        filtered = [str(c) for c in clinical_classes if str(c) in class_to_idx]
        if filtered:
            return filtered
        return [str(c) for c in clinical_classes]
    idx_to_name: Dict[int, str] = {}
    prefer = {name: rank for rank, name in enumerate(CLINICAL_5 + CLINICAL_3 + CLINICAL_4)}
    for name, idx in class_to_idx.items():
        i = int(idx)
        cur = idx_to_name.get(i)
        if cur is None or prefer.get(str(name), 999) < prefer.get(cur, 999):
            idx_to_name[i] = str(name)
    if not idx_to_name:
        return []
    return [idx_to_name[i] for i in range(max(idx_to_name) + 1)]

PREPROCESS_VIEW_DIRS: Dict[str, str] = {
    "axial": "axial",
    "oblique_coronal": "oblique_coronal",
    "coronal": "oblique_coronal",
    "sagittal": "sagittalAD",
    "sagittalAD": "sagittalAD",
    "oblique_coronal_30": "oblique_coronal_30",
    "oblique_coronal_hippo": "oblique_coronal_hippo",
}

PREPROCESS_TISSUES = ("rgb", "gm", "wm", "csf", "overlay", "concat6ch")
OVERLAY_MODES = ("blend", "multiply")


def normalize_preprocess_tissue(tissue: str) -> str:
    t = (tissue or "rgb").strip().lower()
    if t in ("", "anat", "t1", "raw"):
        t = "rgb"
    if t not in PREPROCESS_TISSUES:
        raise ValueError(
            f"Unknown preprocess tissue {tissue!r}; choices: {list(PREPROCESS_TISSUES)}"
        )
    return t


def normalize_overlay_mode(mode: str) -> str:
    m = (mode or "multiply").strip().lower()
    if m not in OVERLAY_MODES:
        raise ValueError(f"Unknown overlay mode {mode!r}; choices: {list(OVERLAY_MODES)}")
    return m


def paired_tissue_png_path(anat_path: str, overlay_tissue: str = "gm") -> str:
    """00.png + gm → 00_gm.png"""
    base, ext = os.path.splitext(anat_path)
    if base.endswith(f"_{overlay_tissue}"):
        return anat_path
    return f"{base}_{overlay_tissue}{ext or '.png'}"


def compose_rgb_tissue_overlay(
    rgb: Image.Image,
    tissue: Image.Image,
    *,
    mode: str = "multiply",
    alpha: float = 0.4,
) -> Image.Image:
    """
    Ghép ảnh anatomical RGB với map mô (grayscale) → RGB 3 kênh cho model.

    multiply: rgb * (1 - α + α * tissue) — giống GM-modulated intensity (paper).
    blend:    (1 - α) * rgb + α * tissue_rgb
    """
    mode = normalize_overlay_mode(mode)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    rgb = rgb.convert("RGB")
    tissue_l = tissue.convert("L")
    if rgb.size != tissue_l.size:
        tissue_l = tissue_l.resize(rgb.size, Image.BICUBIC)

    if mode == "blend":
        tissue_rgb = Image.merge("RGB", (tissue_l, tissue_l, tissue_l))
        return Image.blend(rgb, tissue_rgb, alpha)

    r = np.asarray(rgb, dtype=np.float32)
    t = np.asarray(tissue_l, dtype=np.float32)[:, :, None] / 255.0
    scale = (1.0 - alpha) + alpha * t
    out = np.clip(r * scale, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def load_overlay_composed_image(
    anat_path: str,
    overlay_tissue: str = "gm",
    overlay_mode: str = "multiply",
    overlay_alpha: float = 0.4,
) -> Image.Image:
    tissue_path = paired_tissue_png_path(anat_path, overlay_tissue)
    if not os.path.isfile(tissue_path):
        raise FileNotFoundError(f"Overlay tissue missing: {tissue_path}")
    rgb = Image.open(anat_path)
    tissue = Image.open(tissue_path)
    return compose_rgb_tissue_overlay(
        rgb, tissue, mode=overlay_mode, alpha=overlay_alpha,
    )


def slice_png_basename(slice_idx: int, tissue: str = "rgb") -> str:
    """00.png (rgb) or 00_gm.png / 00_wm.png / 00_csf.png."""
    t = normalize_preprocess_tissue(tissue)
    if t == "rgb":
        return f"{int(slice_idx):02d}.png"
    return f"{int(slice_idx):02d}_{t}.png"


def list_view_slice_pngs(view_dir: str, tissue: str = "rgb", overlay_tissue: str = "gm") -> List[str]:
    """Sorted slice PNG names for one view folder (excludes wrong tissue suffixes)."""
    t = normalize_preprocess_tissue(tissue)
    if t in ("overlay", "concat6ch"):
        names = list_view_slice_pngs(view_dir, "rgb")
        return [n for n in names if os.path.isfile(paired_tissue_png_path(os.path.join(view_dir, n), overlay_tissue))]
    if t == "rgb":
        pat = re.compile(r"^\d{2}\.png$", re.IGNORECASE)
    else:
        pat = re.compile(rf"^\d{{2}}_{re.escape(t)}\.png$", re.IGNORECASE)
    if not os.path.isdir(view_dir):
        return []
    return sorted(n for n in os.listdir(view_dir) if pat.match(n))


def _normalize_log_row(row: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in row.items():
        out[(k or "").strip().lower()] = (v or "").strip() if isinstance(v, str) else v
    scan_id = (out.get("scanid") or out.get("scan_id") or "").replace("\\", "/")
    if scan_id and not out.get("rel_path_scan"):
        out["rel_path_scan"] = scan_id if scan_id.startswith("raw/") else f"raw/{scan_id}"
    if out.get("subjectid") and not out.get("subject_id"):
        out["subject_id"] = out["subjectid"]
    if out.get("label"):
        out["label"] = out["label"].upper()
    if out.get("status"):
        out["status"] = out["status"].upper()
    return out


def load_preprocessing_log(log_path: str) -> Dict[str, Dict[str, str]]:
    """rel_path_scan (raw/<folder>) -> {label, subject_id}."""
    index: Dict[str, Dict[str, str]] = {}
    with open(log_path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = _normalize_log_row(raw)
            if row.get("status") and row["status"] != "SUCCESS":
                continue
            rel = (row.get("rel_path_scan") or "").replace("\\", "/")
            label = (row.get("label") or "").upper()
            if not rel or not label:
                continue
            index[rel] = {
                "label": label,
                "subject_id": (row.get("subject_id") or "").strip(),
            }
    return index


def _split_counts(n: int, ratios: Sequence[float] = SPLIT_RATIOS) -> Tuple[int, int, int]:
    if n <= 0:
        return 0, 0, 0
    raw = [n * r for r in ratios]
    bases = [int(x) for x in raw]
    rem = n - sum(bases)
    if rem > 0:
        order = sorted(
            range(len(ratios)),
            key=lambda i: (raw[i] - bases[i], -i if i > 0 else 0),
            reverse=True,
        )
        for k in range(rem):
            bases[order[k % len(order)]] += 1
    return bases[0], bases[1], bases[2]


def collect_scan_rel_paths(
    preprocess_root: str,
    log_path: str,
    labels: Set[str] | None = None,
    *,
    last_cn: bool = False,
) -> List[str]:
    """Backward-compatible wrapper (single root)."""
    roots = parse_preprocess_roots(preprocess_root)
    label_set = labels or set(CLINICAL_3)
    return collect_scan_keys(roots, label_set, last_cn=last_cn)


def build_random_scan_splits(
    rel_paths: List[str],
    seed: int = 42,
    ratios: Sequence[float] = SPLIT_RATIOS,
    clinical_classes: Sequence[str] | None = None,
    class_map: Dict[str, int] | None = None,
    binary_task: str = "",
    preprocess_roots: Dict[str, str] | None = None,
    last_cn: bool = False,
) -> Dict[str, Any]:
    pool = list(rel_paths)
    rng = random.Random(seed)
    rng.shuffle(pool)
    n_tr, n_va, n_te = _split_counts(len(pool), ratios)
    doc: Dict[str, Any] = {
        "version": 3,
        "split_unit": "scan",
        "split_ratios": list(ratios),
        "seed": seed,
        "train": sorted(pool[:n_tr]),
        "val": sorted(pool[n_tr : n_tr + n_va]),
        "test": sorted(pool[n_tr + n_va :]),
    }
    if clinical_classes:
        doc["clinical_classes"] = list(clinical_classes)
        doc["num_classes"] = len(clinical_classes)
    if class_map:
        doc["class_map"] = dict(class_map)
    if binary_task:
        doc["binary_task"] = binary_task
    if preprocess_roots and len(preprocess_roots) > 1:
        doc["preprocess_roots"] = dict(preprocess_roots)
    if last_cn:
        doc["last_cn"] = True
    return doc


def write_random_scan_splits_json(
    preprocess_root: str,
    output_json: str,
    *,
    log_path: str = "",
    seed: int = 42,
    num_classes: int = 3,
    binary_task: str = "",
    labels: Set[str] | None = None,
    last_cn: bool = False,
    balance_cn: str = "",
) -> Dict[str, Any]:
    roots = parse_preprocess_roots(preprocess_root)
    cfg = resolve_clinical_config(num_classes=num_classes, binary_task=binary_task)
    label_filter = labels or cfg["label_filter"]

    # Step 1: Collect scans with last_cn filter ONLY (no balance yet)
    #   → val/test sẽ chỉ chứa last scan
    rels = collect_scan_keys(roots, set(label_filter), last_cn=last_cn, balance_cn="")
    if not rels:
        raise RuntimeError(
            f"No scans found under {list(roots.values())} with labels {sorted(label_filter)}"
            + (" (after --last-cn CN filter)" if last_cn else "")
        )

    roots_doc: Dict[str, str] = {}
    for chunk in preprocess_root.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        ab = resolve_dataset_path(chunk, kind="preprocess root")
        roots_doc[cohort_id_from_preprocess_path(ab)] = chunk

    # Step 2: Split 70/15/15 from last-cn-only pool
    doc = build_random_scan_splits(
        rels,
        seed=seed,
        clinical_classes=cfg["clinical_classes"],
        class_map=cfg["class_map"],
        binary_task=cfg["binary_task"],
        preprocess_roots=roots_doc if len(roots_doc) > 1 else None,
        last_cn=last_cn,
    )

    # Step 3: Balance CN in TRAIN ONLY by adding first scans
    if balance_cn:
        manifest = load_preprocessing_logs_for_roots(roots)
        target_label = balance_cn.upper()
        train_keys = doc["train"]

        # Count CN and target in train split
        n_cn_train = sum(
            1 for k in train_keys
            if (manifest.get(k) or {}).get("label", "").upper() == "CN"
        )
        n_target_train = sum(
            1 for k in train_keys
            if (manifest.get(k) or {}).get("label", "").upper() == target_label
        )

        if n_cn_train < n_target_train:
            # Find first scans of CN subjects not already in any split
            all_split_keys = set(doc["train"] + doc["val"] + doc["test"])
            added = _find_cn_first_scans_for_balance(
                manifest, all_split_keys, n_target_train - n_cn_train
            )
            doc["train"] = sorted(set(train_keys + added))

        # Record stats
        n_cn_final = sum(
            1 for k in doc["train"]
            if (manifest.get(k) or {}).get("label", "").upper() == "CN"
        )
        n_target_final = sum(
            1 for k in doc["train"]
            if (manifest.get(k) or {}).get("label", "").upper() == target_label
        )
        doc["balance_cn_target"] = target_label
        doc["train_cn_scans"] = n_cn_final
        doc["train_target_scans"] = n_target_final
        doc["balance_cn_added"] = n_cn_final - n_cn_train

    if last_cn:
        manifest = load_preprocessing_logs_for_roots(roots)
        n_cn = sum(1 for k in rels if (manifest.get(k) or {}).get("label") == "CN")
        doc["cn_scans_after_last_cn"] = n_cn

    os.makedirs(os.path.dirname(os.path.abspath(output_json)) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc


def _find_cn_first_scans_for_balance(
    manifest: Dict[str, Dict[str, str]],
    existing_keys: Set[str],
    deficit: int,
) -> List[str]:
    """
    Tìm scan đầu tiên (earliest) của CN subjects để bổ sung vào train.
    Chỉ lấy scan chưa có trong bất kỳ split nào (train/val/test).
    """
    cn_by_subj: Dict[str, List[str]] = defaultdict(list)
    for sk, meta in manifest.items():
        if (meta.get("label") or "").upper() == "CN":
            subj = (meta.get("subject_id") or "").strip() or sk
            cn_by_subj[subj].append(sk)

    candidates: List[str] = []
    for subj, keys in cn_by_subj.items():
        if len(keys) <= 1:
            continue
        sorted_keys = sorted(keys, key=lambda k: session_sort_key(k, manifest[k]))
        first_scan = sorted_keys[0]
        if first_scan not in existing_keys:
            candidates.append(first_scan)

    # Sort for determinism
    candidates.sort(key=lambda k: session_sort_key(k, manifest[k]))
    return candidates[:deficit]


def load_scan_splits_json(path: str) -> Dict[str, List[str]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out: Dict[str, List[str]] = {}
    for phase in ("train", "val", "test"):
        rels = data.get(phase) or []
        out[phase] = [str(r).strip().replace("\\", "/") for r in rels if str(r).strip()]
    return out


def load_scan_splits_meta(path: str) -> Dict[str, Any]:
    """Optional fields from split JSON: class_map, clinical_classes, binary_task."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    meta: Dict[str, Any] = {}
    if isinstance(data.get("class_map"), dict):
        meta["class_map"] = {str(k): int(v) for k, v in data["class_map"].items()}
    if data.get("clinical_classes"):
        meta["clinical_classes"] = [str(x) for x in data["clinical_classes"]]
    if data.get("binary_task"):
        meta["binary_task"] = str(data["binary_task"])
    if data.get("num_classes") is not None:
        meta["num_classes"] = int(data["num_classes"])
    if data.get("preprocess_roots"):
        meta["preprocess_roots"] = {str(k): str(v) for k, v in data["preprocess_roots"].items()}
    if data.get("last_cn"):
        meta["last_cn"] = bool(data["last_cn"])
    return meta


class PreprocessSliceDataset(Dataset):
    """Mỗi sample = 1 lát PNG trong {preprocess_root}/{rel}/{view}/NN.png."""

    def __init__(
        self,
        preprocess_roots: Mapping[str, str],
        rel_path_scans: Sequence[str],
        manifest_index: Dict[str, Dict[str, str]],
        view_subdir: str,
        class_to_idx: Dict[str, int],
        transform=None,
        tissue: str = "rgb",
        overlay_tissue: str = "gm",
        overlay_mode: str = "multiply",
        overlay_alpha: float = 0.4,
        clinical_classes: Sequence[str] | None = None,
        preprocess_root: str = "",
    ) -> None:
        self.preprocess_roots = dict(preprocess_roots)
        if preprocess_root and not self.preprocess_roots:
            self.preprocess_roots = {
                cohort_id_from_preprocess_path(preprocess_root): preprocess_root
            }
        self.transform = transform
        self.tissue = normalize_preprocess_tissue(tissue)
        self.overlay_tissue = (overlay_tissue or "gm").strip().lower()
        self.overlay_mode = normalize_overlay_mode(overlay_mode)
        self.overlay_alpha = float(overlay_alpha)
        self.class_to_idx = dict(class_to_idx)
        self.classes = display_classes_from_map(class_to_idx, clinical_classes)
        self.samples: List[Tuple[str, int]] = []
        self.targets: List[int] = []
        cohort_ids = set(self.preprocess_roots)

        for scan_key in rel_path_scans:
            scan_key = scan_key.replace("\\", "/")
            meta = manifest_index.get(scan_key)
            if not meta:
                _, rel_only = parse_scan_key(scan_key, cohort_ids)
                meta = manifest_index.get(rel_only)
                if meta:
                    scan_key = rel_only
            if not meta:
                continue
            label = meta["label"].upper()
            if label not in class_to_idx:
                continue
            y = class_to_idx[label]
            view_dir = os.path.join(scan_abs_dir(self.preprocess_roots, scan_key), view_subdir)
            if not os.path.isdir(view_dir):
                continue
            for name in list_view_slice_pngs(view_dir, self.tissue, self.overlay_tissue):
                path = os.path.join(view_dir, name)
                self.samples.append((path, y))
                self.targets.append(y)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, y = self.samples[index]
        if self.tissue == "concat6ch":
            import torch as _torch
            img_rgb = Image.open(path)
            if img_rgb.mode != "RGB":
                img_rgb = img_rgb.convert("RGB")
            tissue_path = paired_tissue_png_path(path, self.overlay_tissue)
            if os.path.isfile(tissue_path):
                img_gm = Image.open(tissue_path).convert("RGB")
            else:
                img_gm = img_rgb.copy()
            if self.transform is not None:
                seed = _torch.randint(0, 2**32, (1,)).item()
                _torch.manual_seed(seed)
                img_rgb = self.transform(img_rgb)
                _torch.manual_seed(seed)
                img_gm = self.transform(img_gm)
            else:
                import torchvision.transforms.functional as TF
                img_rgb = TF.to_tensor(img_rgb)
                img_gm = TF.to_tensor(img_gm)
            return _torch.cat([img_rgb, img_gm], dim=0), y
        elif self.tissue == "overlay":
            img = load_overlay_composed_image(
                path,
                overlay_tissue=self.overlay_tissue,
                overlay_mode=self.overlay_mode,
                overlay_alpha=self.overlay_alpha,
            )
        else:
            img = Image.open(path)
            if img.mode != "RGB":
                img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


DEFAULT_MULTIVIEW_VIEW_KEYS = ("axial", "oblique_coronal_hippo", "sagittal")


def parse_multiview_view_keys(raw: str | Sequence[str] | None = None) -> tuple[str, ...]:
    """Resolve view keys for 12-class flattened training.

    Keys are CLI names (``oblique_coronal_hippo``, ``sagittal``); folders come from
    ``PREPROCESS_VIEW_DIRS`` (e.g. ``sagittal`` → ``sagittalAD`` on disk).
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return DEFAULT_MULTIVIEW_VIEW_KEYS
    if isinstance(raw, str):
        keys = [k.strip() for k in raw.split(",") if k.strip()]
    else:
        keys = [str(k).strip() for k in raw if str(k).strip()]
    if not keys:
        return DEFAULT_MULTIVIEW_VIEW_KEYS
    for k in keys:
        if k not in PREPROCESS_VIEW_DIRS:
            raise ValueError(
                f"Unknown multiview key {k!r}; choices: {sorted(PREPROCESS_VIEW_DIRS)}"
            )
    return tuple(keys)


class MultiViewPreprocessSliceDataset(Dataset):
    """12-class dataset: mỗi sample = 1 lát PNG, label = view_offset + class_index.

    Gộp nhiều view vào 1 dataset. Với 4 class gốc (CN, EMCI, LMCI, AD) × 3 view → 12 class:
      0: axial-CN, 1: axial-EMCI, 2: axial-LMCI, 3: axial-AD,
      4: oblique_coronal_hippo-CN, ..., 7: oblique_coronal_hippo-AD,
      8: sagittal-CN, ..., 11: sagittal-AD.

    Args:
        views: View keys (``axial``, ``oblique_coronal_hippo``, ``sagittal``, …).
        class_to_idx: Mapping label gốc → index (0..N-1), ví dụ {"CN":0,"EMCI":1,...}.
        num_base_classes: Số class gốc (4). Label cuối = view_idx * num_base_classes + base_label.
    """

    MULTIVIEW_ORDER = DEFAULT_MULTIVIEW_VIEW_KEYS

    def __init__(
        self,
        preprocess_roots: Mapping[str, str],
        rel_path_scans: Sequence[str],
        manifest_index: Dict[str, Dict[str, str]],
        views: Sequence[str] | None = None,
        class_to_idx: Dict[str, int] | None = None,
        transform=None,
        tissue: str = "rgb",
        overlay_tissue: str = "gm",
        overlay_mode: str = "multiply",
        overlay_alpha: float = 0.4,
        clinical_classes: Sequence[str] | None = None,
        preprocess_root: str = "",
    ) -> None:
        self.preprocess_roots = dict(preprocess_roots)
        if preprocess_root and not self.preprocess_roots:
            self.preprocess_roots = {
                cohort_id_from_preprocess_path(preprocess_root): preprocess_root
            }
        self.transform = transform
        self.tissue = normalize_preprocess_tissue(tissue)
        self.overlay_tissue = (overlay_tissue or "gm").strip().lower()
        self.overlay_mode = normalize_overlay_mode(overlay_mode)
        self.overlay_alpha = float(overlay_alpha)

        self.view_keys = list(parse_multiview_view_keys(views))
        self.view_subdirs = [PREPROCESS_VIEW_DIRS[k] for k in self.view_keys]
        self.class_to_idx = dict(class_to_idx or {})
        self.num_base_classes = len(self.class_to_idx) if self.class_to_idx else 4
        self.num_classes = self.num_base_classes * len(self.view_keys)

        # Build display class names: axial-CN, oblique_coronal_hippo-EMCI, sagittal-AD, …
        base_names = clinical_classes or sorted(self.class_to_idx, key=lambda k: self.class_to_idx[k])
        self.classes: List[str] = []
        for view_key in self.view_keys:
            for name in base_names:
                self.classes.append(f"{view_key}-{name}")

        # Build multiview class_to_idx (composite)
        self.multiview_class_to_idx: Dict[str, int] = {}
        for v_idx, view_key in enumerate(self.view_keys):
            for label, base_idx in self.class_to_idx.items():
                composite_key = f"{view_key}-{label}"
                self.multiview_class_to_idx[composite_key] = v_idx * self.num_base_classes + base_idx

        self.samples: List[Tuple[str, int]] = []
        self.targets: List[int] = []
        cohort_ids = set(self.preprocess_roots)

        for scan_key in rel_path_scans:
            scan_key = scan_key.replace("\\", "/")
            meta = manifest_index.get(scan_key)
            if not meta:
                _, rel_only = parse_scan_key(scan_key, cohort_ids)
                meta = manifest_index.get(rel_only)
                if meta:
                    scan_key = rel_only
            if not meta:
                continue
            label = meta["label"].upper()
            if label not in self.class_to_idx:
                continue
            base_y = self.class_to_idx[label]

            scan_dir = scan_abs_dir(self.preprocess_roots, scan_key)
            for v_idx, view_subdir in enumerate(self.view_subdirs):
                composite_y = v_idx * self.num_base_classes + base_y
                view_dir = os.path.join(scan_dir, view_subdir)
                if not os.path.isdir(view_dir):
                    continue
                for name in list_view_slice_pngs(view_dir, self.tissue, self.overlay_tissue):
                    path = os.path.join(view_dir, name)
                    self.samples.append((path, composite_y))
                    self.targets.append(composite_y)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, y = self.samples[index]
        if self.tissue == "overlay":
            img = load_overlay_composed_image(
                path,
                overlay_tissue=self.overlay_tissue,
                overlay_mode=self.overlay_mode,
                overlay_alpha=self.overlay_alpha,
            )
        else:
            img = Image.open(path)
            if img.mode != "RGB":
                img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


class PreprocessTriViewDataset(Dataset):
    """Một sample = 1 scan, 3 view × S lát RGB.

    Layout: {preprocess_root}/{rel}/{view_subdir}/{idx:02d}.png or {idx:02d}_gm.png
    Output: (3, S, 3, H, W)
    """

    DEFAULT_VIEWS = ("axial", "coronal", "sagittal")

    def __init__(
        self,
        preprocess_roots: Mapping[str, str],
        rel_path_scans: Sequence[str],
        manifest_index: Dict[str, Dict[str, str]],
        view_names: Sequence[str],
        slice_indices: Sequence[int],
        class_to_idx: Dict[str, int],
        transform=None,
        tissue: str = "rgb",
        overlay_tissue: str = "gm",
        overlay_mode: str = "multiply",
        overlay_alpha: float = 0.4,
        clinical_classes: Sequence[str] | None = None,
        preprocess_root: str = "",
    ) -> None:
        self.preprocess_roots = dict(preprocess_roots)
        if preprocess_root and not self.preprocess_roots:
            self.preprocess_roots = {
                cohort_id_from_preprocess_path(preprocess_root): preprocess_root
            }
        self.view_names = tuple(view_names)
        self.slice_indices = tuple(slice_indices)
        self.tissue = normalize_preprocess_tissue(tissue)
        self.overlay_tissue = (overlay_tissue or "gm").strip().lower()
        self.overlay_mode = normalize_overlay_mode(overlay_mode)
        self.overlay_alpha = float(overlay_alpha)
        self.transform = transform
        self.class_to_idx = dict(class_to_idx)
        self.classes = display_classes_from_map(class_to_idx, clinical_classes)
        cohort_ids = set(self.preprocess_roots)

        self._view_subdirs: List[str] = []
        for v in self.view_names:
            if v not in PREPROCESS_VIEW_DIRS:
                raise ValueError(
                    f"Unknown view {v!r}; choices: {sorted(PREPROCESS_VIEW_DIRS)}"
                )
            self._view_subdirs.append(PREPROCESS_VIEW_DIRS[v])

        self.samples: List[Tuple[str, int]] = []
        self.targets: List[int] = []
        for scan_key in rel_path_scans:
            scan_key = scan_key.replace("\\", "/")
            meta = manifest_index.get(scan_key)
            if not meta:
                _, rel_only = parse_scan_key(scan_key, cohort_ids)
                meta = manifest_index.get(rel_only)
                if meta:
                    scan_key = rel_only
            if not meta:
                continue
            label = meta["label"].upper()
            if label not in class_to_idx:
                continue
            scan_dir = scan_abs_dir(self.preprocess_roots, scan_key)
            if not self._scan_has_all_views(scan_dir):
                continue
            self.samples.append((scan_key, class_to_idx[label]))
            self.targets.append(class_to_idx[label])

        if not self.samples:
            raise RuntimeError(
                f"No tri-view scans under {list(self.preprocess_roots.values())} "
                f"(views={self.view_names}, slices={self.slice_indices})."
            )

    def _scan_has_all_views(self, scan_dir: str) -> bool:
        if not os.path.isdir(scan_dir):
            return False
        for sub in self._view_subdirs:
            view_dir = os.path.join(scan_dir, sub)
            if not os.path.isdir(view_dir):
                return False
            for i in self.slice_indices:
                if self.tissue == "overlay":
                    anat = os.path.join(view_dir, slice_png_basename(i, "rgb"))
                    tissue_fn = slice_png_basename(i, self.overlay_tissue)
                    if not os.path.isfile(anat) or not os.path.isfile(os.path.join(view_dir, tissue_fn)):
                        return False
                    continue
                fn = slice_png_basename(i, self.tissue)
                if not os.path.isfile(os.path.join(view_dir, fn)):
                    return False
        return True

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        scan_key, y = self.samples[index]
        scan_dir = scan_abs_dir(self.preprocess_roots, scan_key)
        views = []
        for sub in self._view_subdirs:
            stack = []
            view_dir = os.path.join(scan_dir, sub)
            for i in self.slice_indices:
                anat_path = os.path.join(view_dir, slice_png_basename(i, "rgb"))
                if self.tissue == "overlay":
                    img = load_overlay_composed_image(
                        anat_path,
                        overlay_tissue=self.overlay_tissue,
                        overlay_mode=self.overlay_mode,
                        overlay_alpha=self.overlay_alpha,
                    )
                else:
                    path = os.path.join(view_dir, slice_png_basename(i, self.tissue))
                    img = Image.open(path)
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                if self.transform is not None:
                    img = self.transform(img)
                else:
                    import torchvision.transforms.functional as TF
                    img = TF.to_tensor(img)
                stack.append(img)
            views.append(torch.stack(stack, dim=0))
        return torch.stack(views, dim=0), y


def parse_fusion_slice_indices(spec: str) -> Tuple[int, ...]:
    s = (spec or DEFAULT_FUSION_SLICE_INDICES).strip()
    out = tuple(int(x) for x in s.split(",") if x.strip() != "")
    if not out:
        raise ValueError("fusion_slice_indices must be non-empty")
    return out


def _overlay_loader_kwargs(args) -> Dict[str, Any]:
    return dict(
        overlay_tissue=getattr(args, "overlay_tissue", "gm"),
        overlay_mode=getattr(args, "overlay_mode", "multiply"),
        overlay_alpha=float(getattr(args, "overlay_alpha", 0.4)),
    )


def resolve_loader_class_map(
    args: Any,
    split_meta: Mapping[str, Any],
) -> Dict[str, int]:
    """class_map từ args, split JSON, hoặc mặc định CN/MCI/AD."""
    clinical_map = getattr(args, "class_map", None)
    if isinstance(clinical_map, dict):
        return dict(clinical_map)
    meta_map = split_meta.get("class_map")
    if isinstance(meta_map, dict) and meta_map:
        return {str(k): int(v) for k, v in meta_map.items()}
    return {name: i for i, name in enumerate(CLINICAL_3)}


def _tissue_log_suffix(tissue: str, args) -> str:
    if tissue != "overlay":
        return tissue
    kw = _overlay_loader_kwargs(args)
    return (
        f"overlay({kw['overlay_tissue']},{kw['overlay_mode']},"
        f"alpha={kw['overlay_alpha']:.2f})"
    )


def create_preprocess_htfv_loaders(args, data_config, logger=None):
    from utils.triview_dataset import build_triview_transform

    splits_path = resolve_dataset_path(args.scan_splits_json, kind="scan splits JSON")
    split_meta = load_scan_splits_meta(splits_path)
    roots = resolve_preprocess_roots(args.preprocess_root, split_meta)

    view_names = [
        v.strip()
        for v in (getattr(args, "view_names", "") or "axial,coronal,sagittal").split(",")
        if v.strip()
    ]
    slice_indices = parse_fusion_slice_indices(getattr(args, "fusion_slice_indices", ""))
    tissue = normalize_preprocess_tissue(getattr(args, "preprocess_tissue", "rgb"))

    manifest_index = load_preprocessing_logs_for_roots(roots)
    splits = load_scan_splits_json(splits_path)
    clinical_classes = split_meta.get("clinical_classes")
    if getattr(args, "binary_task", ""):
        clinical_classes = resolve_clinical_config(binary_task=args.binary_task)["clinical_classes"]
    val_phase = args.val_split if args.val_split in ("val", "test") else "val"
    if val_phase not in splits or not splits[val_phase]:
        val_phase = "val"

    clinical_map = resolve_loader_class_map(args, split_meta)

    img_size = data_config["input_size"][-1]
    crop_pct = float(getattr(args, "crop_pct", None) or data_config.get("crop_pct") or 0.875)
    train_tf = build_triview_transform(
        True, img_size, data_config["mean"], data_config["std"], crop_pct,
    )
    val_tf = build_triview_transform(
        False, img_size, data_config["mean"], data_config["std"], crop_pct,
    )

    ds_kw = dict(
        preprocess_roots=roots,
        manifest_index=manifest_index,
        view_names=view_names,
        slice_indices=slice_indices,
        class_to_idx=clinical_map,
        clinical_classes=clinical_classes,
        tissue=tissue,
        **_overlay_loader_kwargs(args),
    )
    dataset_train = PreprocessTriViewDataset(
        rel_path_scans=splits["train"], transform=train_tf, **ds_kw,
    )
    dataset_eval = PreprocessTriViewDataset(
        rel_path_scans=splits[val_phase], transform=val_tf, **ds_kw,
    )

    if logger:
        logger.info(
            "HTFV preprocess raw: roots=%s  splits=%s  views=%s  dirs=%s  "
            "tissue=%s  slice_idx=%s  S=%s  train_scans=%s  val_scans=%s  classes=%s",
            list(roots.keys()),
            splits_path,
            view_names,
            [PREPROCESS_VIEW_DIRS[v] for v in view_names],
            tissue,
            ",".join(f"{i:02d}" for i in slice_indices),
            len(slice_indices),
            len(dataset_train),
            len(dataset_eval),
            dataset_train.classes,
        )
        if tissue == "overlay":
            kw = _overlay_loader_kwargs(args)
            logger.info(
                "HTFV overlay: tissue=%s mode=%s alpha=%.2f",
                kw["overlay_tissue"], kw["overlay_mode"], kw["overlay_alpha"],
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


def create_preprocess_loaders(args, data_config, logger=None):
    from utils.triview_dataset import build_triview_transform

    splits_path = resolve_dataset_path(args.scan_splits_json, kind="scan splits JSON")
    split_meta = load_scan_splits_meta(splits_path)
    roots = resolve_preprocess_roots(args.preprocess_root, split_meta)

    view_key = (getattr(args, "preprocess_view", "") or "axial").strip()

    # Multi-view mode: gộp tất cả view vào 1 dataset với label = view*N + class
    use_multiview = view_key.lower() in ("all", "multiview", "all_views")

    if not use_multiview:
        if view_key not in PREPROCESS_VIEW_DIRS:
            raise ValueError(
                f"Unknown --preprocess-view {view_key!r}; "
                f"choices: {sorted(PREPROCESS_VIEW_DIRS) + ['all']}"
            )
        view_subdir = PREPROCESS_VIEW_DIRS[view_key]

    tissue = normalize_preprocess_tissue(getattr(args, "preprocess_tissue", "rgb"))

    manifest_index = load_preprocessing_logs_for_roots(roots)
    splits = load_scan_splits_json(splits_path)
    clinical_classes = split_meta.get("clinical_classes")
    if getattr(args, "binary_task", ""):
        clinical_classes = resolve_clinical_config(binary_task=args.binary_task)["clinical_classes"]
    val_phase = args.val_split if args.val_split in ("val", "test") else "val"
    if val_phase not in splits or not splits[val_phase]:
        val_phase = "val"

    clinical_map = resolve_loader_class_map(args, split_meta)

    img_size = data_config["input_size"][-1]
    crop_pct = float(getattr(args, "crop_pct", None) or data_config.get("crop_pct") or 0.875)
    train_tf = build_triview_transform(
        True, img_size, data_config["mean"], data_config["std"], crop_pct,
    )
    val_tf = build_triview_transform(
        False, img_size, data_config["mean"], data_config["std"], crop_pct,
    )

    if use_multiview:
        multiview_views = list(parse_multiview_view_keys(getattr(args, "multiview_views", None)))
        ds_kw = dict(
            preprocess_roots=roots,
            manifest_index=manifest_index,
            views=multiview_views,
            class_to_idx=clinical_map,
            clinical_classes=clinical_classes,
            tissue=tissue,
            **_overlay_loader_kwargs(args),
        )
        dataset_train = MultiViewPreprocessSliceDataset(
            rel_path_scans=splits["train"], transform=train_tf, **ds_kw,
        )
        dataset_eval = MultiViewPreprocessSliceDataset(
            rel_path_scans=splits[val_phase], transform=val_tf, **ds_kw,
        )
    else:
        ds_kw = dict(
            preprocess_roots=roots,
            manifest_index=manifest_index,
            view_subdir=view_subdir,
            class_to_idx=clinical_map,
            clinical_classes=clinical_classes,
            tissue=tissue,
            **_overlay_loader_kwargs(args),
        )
        dataset_train = PreprocessSliceDataset(
            rel_path_scans=splits["train"], transform=train_tf, **ds_kw,
        )
        dataset_eval = PreprocessSliceDataset(
            rel_path_scans=splits[val_phase], transform=val_tf, **ds_kw,
        )

    if len(dataset_train) == 0:
        if tissue == "overlay":
            hint = "00.png + 00_gm.png pairs"
        elif tissue == "rgb":
            hint = "00.png"
        else:
            hint = f"*_{tissue}.png"
        view_info = "all views" if use_multiview else f"view={view_subdir}"
        raise RuntimeError(
            f"No training PNGs for {view_info} tissue={tissue} under {list(roots.values())} "
            f"(expect {hint}; check preprocess export and --scan-splits-json)."
        )

    if logger:
        if use_multiview:
            logger.info(
                "Preprocess raw MULTI-VIEW: roots=%s  view_keys=%s  view_dirs=%s  tissue=%s  splits=%s  "
                "train_scans=%d train_pngs=%d  val_scans=%d val_pngs=%d  "
                "num_classes=%d  classes=%s%s",
                list(roots.keys()),
                multiview_views,
                [PREPROCESS_VIEW_DIRS[k] for k in multiview_views],
                _tissue_log_suffix(tissue, args),
                splits_path,
                len(splits["train"]),
                len(dataset_train),
                len(splits[val_phase]),
                len(dataset_eval),
                dataset_train.num_classes,
                dataset_train.classes,
                "  last_cn=1" if split_meta.get("last_cn") else "",
            )
        else:
            logger.info(
                "Preprocess raw: roots=%s  view=%s (%s)  tissue=%s  splits=%s  "
                "train_scans=%d train_pngs=%d  val_scans=%d val_pngs=%d  classes=%s%s",
                list(roots.keys()),
                view_key,
                view_subdir,
                _tissue_log_suffix(tissue, args),
                splits_path,
                len(splits["train"]),
                len(dataset_train),
                len(splits[val_phase]),
                len(dataset_eval),
                dataset_train.classes,
                "  last_cn=1" if split_meta.get("last_cn") else "",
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
