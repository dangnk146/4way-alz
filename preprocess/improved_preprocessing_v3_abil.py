#!/usr/bin/env python3
"""
MRI preprocessing v3 for AIBL dataset:
  DICOM → HD-BET → 3 views × top-N entropy slices → PNG (+ GM).

AIBL directory structure:
  AIBL/
    {RID}/
      MPRAGE_ADNI_confirmed/
        {date_time}/              e.g. 2014-01-13_15_05_14.0
          {ImageID}/              e.g. I266797 (variable)
            *.dcm

Label from CSV (aibl_pdxconv_01-Jun-2018.csv):
  DXCURREN: 1=CN, 2=MCI, 3=AD
  Match by RID + VISCODE (bl, m18, m36, ...)

Scan selection:
  MCI / khác → first + last / subject

Usage:
  python improved_preprocessing_v3_abil.py \
    --dataset_root /content/aibl/AIBL \
    --output_root /content/aibl/preprocess \
    --label_csv /content/drive/MyDrive/dataset-alheizmer/aibl/aibl_pdxconv_01-Jun-2018.csv
"""
import os
import re
import shutil
import argparse
import SimpleITK as sitk
import numpy as np
import cv2
import subprocess
import csv
import time
import tempfile
from datetime import datetime
from tqdm import tqdm
import gc
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp
from scipy.ndimage import gaussian_filter
from sklearn.mixture import GaussianMixture
from collections import defaultdict

# ==============================================================================
# RUN CONFIG
# ==============================================================================
FORCE = True          # True = chạy lại cả scan đã SUCCESS trong log
NUM_SLICES = 20       # export / view → 00.png … 19.png
SPACING_MM = 1.0      # volume resampled 1 mm RAS
HD_BET_DEVICE = "cuda" # cuda | cpu
NUM_WORKERS = 4
BATCH_SIZE = 10
TARGET_SIZE = (224, 224)
SLICE_CHANNELS = 3
EXTRACT_GM = True
TISSUE_GMM_SAMPLES = 300000
TISSUE_GMM_SIGMA = 0.0
TISSUE_SLICE_SIGMA_MM = 1.0

THREE_POINT_SAMPLE_LABELS = frozenset({"CN", "AD"})
MAX_SCANS_BEFORE_THIN = 3

# AIBL DXCURREN mapping
DXCURREN_MAP = {1: "CN", 2: "MCI", 3: "AD"}

# AIBL modality folder
AIBL_MODALITY_FOLDER = "MPRAGE_ADNI_confirmed"


# ==============================================================================
# UTILITY FUNCTIONS (same as ADNI pipeline)
# ==============================================================================

def _stream_subprocess(cmd, cwd, prefix, timeout=None):
    start = time.time()
    try:
        proc = subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
    except FileNotFoundError as e:
        return 127, str(e)
    captured = []
    deadline = (start + timeout) if timeout else None
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                captured.append(line)
            if deadline and time.time() > deadline:
                proc.kill()
                break
    finally:
        try:
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    rc = proc.returncode if proc.returncode is not None else -1
    return rc, "\n".join(captured)


def extract_slice_np(volume_np, axis, idx):
    if axis == 0:
        return volume_np[idx, :, :]
    if axis == 1:
        return volume_np[:, idx, :]
    return volume_np[:, :, idx]


def calculate_slice_entropy(slice_img):
    normalized = normalize_intensity(slice_img)
    slice_uint8 = (normalized * 255).astype(np.uint8)
    hist, _ = np.histogram(slice_uint8, bins=256, range=(0, 256))
    hist = hist.astype(float)
    hist_sum = hist.sum()
    if hist_sum <= 0:
        return 0.0
    hist = hist / hist_sum
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def normalize_intensity(image_np):
    p1, p99 = np.percentile(image_np, (1, 99))
    if p99 > p1:
        return np.clip((image_np - p1) / (p99 - p1), 0, 1)
    return np.zeros_like(image_np, dtype=np.float32)


def find_brain_center(volume_np):
    """Center of brain mass after skull stripping (Z, Y, X)."""
    thresh = np.percentile(volume_np, 10)
    mask = volume_np > thresh
    coords = np.where(mask)
    if len(coords[0]) == 0:
        return None
    return (
        int(np.mean(coords[0])),
        int(np.mean(coords[1])),
        int(np.mean(coords[2])),
    )


def select_best_slices(volume_np, axis, num_slices):
    total_slices = volume_np.shape[axis]
    if num_slices >= total_slices:
        return list(range(total_slices))
    entropies = []
    for i in range(total_slices):
        entropy = calculate_slice_entropy(extract_slice_np(volume_np, axis, i))
        entropies.append(entropy)
    sorted_indices = np.argsort(entropies)[::-1]
    return sorted(sorted_indices[:num_slices].tolist())


def select_anatomical_slices(volume_np, axis, num_slices, view_name, spacing_mm=SPACING_MM):
    """
    Entropy-ranked selection within anatomical window around brain center.
    """
    total_slices = volume_np.shape[axis]
    center = find_brain_center(volume_np)
    if center is None:
        return select_best_slices(volume_np, axis, num_slices)
    cz, cy, cx = center
    if view_name in ("axial",):
        center_idx = cz - 20
        window_mm = 30.0
    elif view_name in ("sagittal", "sagittalAD"):
        center_idx = cx - 15
        window_mm = 25.0
    elif view_name in ("oblique_coronal",):
        center_idx = cy - 25
        window_mm = 30.0
    elif view_name in ("oblique_coronal_hippo",):
        # After 25° rotation, hippocampus is roughly centered in coronal plane.
        # Use a tighter window centered on hippocampal region.
        center_idx = cy - 10
        window_mm = 25.0
    else:
        center_idx = total_slices // 2
        window_mm = 40.0
    window_slices = int(round(window_mm / spacing_mm))
    start = max(0, center_idx - window_slices)
    end = min(total_slices, center_idx + window_slices + 1)
    if start >= end:
        return select_best_slices(volume_np, axis, num_slices)
    entropies = []
    for i in range(start, end):
        entropy = calculate_slice_entropy(extract_slice_np(volume_np, axis, i))
        entropies.append((i, entropy))
    entropies.sort(key=lambda x: x[1], reverse=True)
    selected = [idx for idx, _ in entropies[:num_slices]]
    selected.sort()
    return selected


def process_and_save_slice(slice_img, output_path, target_size, channels=3):
    normalized = normalize_intensity(slice_img)
    slice_uint8 = (normalized * 255).astype(np.uint8)
    threshold = np.percentile(slice_uint8, 5)
    binary_mask = slice_uint8 > threshold
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if np.any(rows) and np.any(cols):
        row_idxs = np.where(rows)[0]
        col_idxs = np.where(cols)[0]
        y_min, y_max = row_idxs[0], row_idxs[-1] + 1
        x_min, x_max = col_idxs[0], col_idxs[-1] + 1
        padding = 5
        h, w = slice_uint8.shape
        y_min = max(0, y_min - padding)
        y_max = min(h, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(w, x_max + padding)
        cropped = slice_uint8[y_min:y_max, x_min:x_max]
    else:
        cropped = slice_uint8
    resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_CUBIC)
    if channels == 3:
        out = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    else:
        out = resized
    cv2.imwrite(output_path, out)


def smooth_tissue_slice_2d(slice_arr, sigma_mm, spacing_mm=1.0):
    if sigma_mm is None or float(sigma_mm) <= 0:
        return slice_arr
    sigma_vox = float(sigma_mm) / max(float(spacing_mm), 1e-6)
    return np.clip(gaussian_filter(slice_arr.astype(np.float32), sigma=sigma_vox), 0.0, 1.0)


def tissue_segment_gmm(volume_np, n_samples=300000, sigma=0.0):
    mask = volume_np > 0
    voxels = volume_np[mask].reshape(-1, 1).astype(np.float64)
    if len(voxels) == 0:
        z = np.zeros_like(volume_np, dtype=np.float32)
        return z.copy(), z.copy(), z.copy()
    n_fit = min(int(n_samples), len(voxels))
    rng = np.random.default_rng(42)
    sample = voxels[rng.choice(len(voxels), n_fit, replace=False)]
    gmm = GaussianMixture(
        n_components=3, covariance_type="full", random_state=42, max_iter=100, n_init=3,
    )
    gmm.fit(sample)
    probs = gmm.predict_proba(voxels)
    order = np.argsort(gmm.means_.flatten())
    csf_map = np.zeros_like(volume_np, dtype=np.float32)
    gm_map = np.zeros_like(volume_np, dtype=np.float32)
    wm_map = np.zeros_like(volume_np, dtype=np.float32)
    csf_map[mask] = probs[:, order[0]].astype(np.float32)
    gm_map[mask] = probs[:, order[1]].astype(np.float32)
    wm_map[mask] = probs[:, order[2]].astype(np.float32)
    if sigma > 0:
        csf_map = gaussian_filter(csf_map, sigma=sigma)
        gm_map = gaussian_filter(gm_map, sigma=sigma)
        wm_map = gaussian_filter(wm_map, sigma=sigma)
        total = csf_map + gm_map + wm_map
        total[total < 1e-8] = 1.0
        csf_map /= total
        gm_map /= total
        wm_map /= total
        csf_map[~mask] = 0
        gm_map[~mask] = 0
        wm_map[~mask] = 0
    return gm_map, wm_map, csf_map


def process_and_save_gm_slice(gm_slice, wm_slice, csf_slice, output_path, target_size,
                              slice_sigma_mm=0.0, spacing_mm=1.0):
    if slice_sigma_mm and float(slice_sigma_mm) > 0:
        gm_slice = smooth_tissue_slice_2d(gm_slice, slice_sigma_mm, spacing_mm)
        wm_slice = smooth_tissue_slice_2d(wm_slice, slice_sigma_mm, spacing_mm)
        csf_slice = smooth_tissue_slice_2d(csf_slice, slice_sigma_mm, spacing_mm)
        total = gm_slice + wm_slice + csf_slice
        total[total < 1e-8] = 1.0
        gm_slice = gm_slice / total
    tissue_sum = gm_slice + wm_slice + csf_slice
    tissue_uint8 = (tissue_sum * 255).astype(np.uint8)
    binary_mask = tissue_uint8 > 10
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if np.any(rows) and np.any(cols):
        row_idxs = np.where(rows)[0]
        col_idxs = np.where(cols)[0]
        y_min, y_max = row_idxs[0], row_idxs[-1] + 1
        x_min, x_max = col_idxs[0], col_idxs[-1] + 1
        padding = 5
        h, w = gm_slice.shape
        y_min = max(0, y_min - padding)
        y_max = min(h, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(w, x_max + padding)
        gm_crop = gm_slice[y_min:y_max, x_min:x_max]
    else:
        gm_crop = gm_slice
    gm_resized = cv2.resize(gm_crop, target_size, interpolation=cv2.INTER_CUBIC)
    base, ext = os.path.splitext(output_path)
    cv2.imwrite(f"{base}_gm{ext}", (np.clip(gm_resized, 0, 1) * 255).astype(np.uint8))


def _reslice_oblique_hippocampal(volume_np, angle_deg=25.0):
    """
    Reslice volume by rotating around the Left-Right axis (X in RAS, axis=2 in ZYX array).

    This tilts the coronal plane anteriorly by ~25° so that resulting coronal slices
    (axis=1 after rotation) are approximately perpendicular to the hippocampal
    long axis. Standard hippocampal MRI protocol uses 20-30° oblique coronal.

    Volume is in RAS orientation after preprocessing: shape = (Z, Y, X) = (S→I, P→A, L→R).
    Rotation around X (L-R axis) means rotating in the Z-Y plane (sagittal rotation).

    Args:
        volume_np: 3D numpy array (Z, Y, X) in RAS orientation, 1mm isotropic.
        angle_deg: Tilt angle in degrees. Positive = anterior tip goes inferior.
                   25° is typical for perpendicular-to-hippocampus.
    Returns:
        Rotated volume (same dtype), padded to fit without cropping.
    """
    from scipy.ndimage import affine_transform

    angle_rad = np.deg2rad(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    nz, ny, nx = volume_np.shape

    # Rotation matrix in Z-Y plane (around X axis):
    # Z' =  cos(a)*Z + sin(a)*Y
    # Y' = -sin(a)*Z + cos(a)*Y
    # X' = X
    # In matrix form for affine_transform (which uses inverse mapping):
    rot_matrix = np.array([
        [cos_a,  sin_a, 0],
        [-sin_a, cos_a, 0],
        [0,      0,     1],
    ], dtype=np.float64)

    # Compute output size to avoid cropping
    corners = np.array([
        [0, 0, 0], [nz, 0, 0], [0, ny, 0], [0, 0, nx],
        [nz, ny, 0], [nz, 0, nx], [0, ny, nx], [nz, ny, nx],
    ], dtype=np.float64)
    center = np.array([nz / 2.0, ny / 2.0, nx / 2.0])
    rotated_corners = (corners - center) @ rot_matrix.T + center
    out_min = rotated_corners.min(axis=0)
    out_max = rotated_corners.max(axis=0)
    out_shape = np.ceil(out_max - out_min).astype(int)

    # Offset so that center maps to center of output
    out_center = out_shape / 2.0
    offset = center - rot_matrix @ out_center

    rotated = affine_transform(
        volume_np.astype(np.float32),
        rot_matrix,
        offset=offset,
        output_shape=tuple(out_shape),
        order=1,  # bilinear
        mode='constant',
        cval=0.0,
    )
    return rotated.astype(volume_np.dtype) if volume_np.dtype != np.float32 else rotated


def resample_image_to_1mm(image_sitk):
    original_spacing = image_sitk.GetSpacing()
    original_size = image_sitk.GetSize()
    new_size = [int(round(s * sp / 1.0)) for s, sp in zip(original_size, original_spacing)]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing((1.0, 1.0, 1.0))
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image_sitk.GetDirection())
    resampler.SetOutputOrigin(image_sitk.GetOrigin())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(image_sitk)


# ==============================================================================
# AIBL LABEL LOADING
# ==============================================================================

def viscode_to_months(viscode):
    """Convert VISCODE (bl, m18, m36, ...) to month number for matching."""
    if viscode == "bl":
        return 0
    m = re.match(r"m(\d+)", viscode)
    if m:
        return int(m.group(1))
    return -1


def load_aibl_labels(csv_path):
    """
    Load AIBL diagnosis CSV.
    Returns dict: {RID: [(VISCODE, months, label_str), ...]} sorted by months.
    """
    labels = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalize keys
            norm_row = {}
            for k, v in row.items():
                nk = (k or "").strip().lstrip("\ufeff").strip('"')
                norm_row[nk] = (v or "").strip().strip('"')

            rid = norm_row.get("RID", "").strip()
            viscode = norm_row.get("VISCODE", "").strip()
            dxcurren_str = norm_row.get("DXCURREN", "").strip()

            if not rid or not dxcurren_str:
                continue
            try:
                dxcurren = int(dxcurren_str)
            except ValueError:
                continue

            label = DXCURREN_MAP.get(dxcurren, None)
            if label is None:
                continue

            months = viscode_to_months(viscode)
            labels[rid].append((viscode, months, label))

    # Sort each subject's visits by months
    for rid in labels:
        labels[rid].sort(key=lambda x: x[1])

    return labels


def match_aibl_label(rid, session_date_str, labels_dict):
    """
    Match label for a given RID and session date.

    Strategy:
      1. Parse session date → compute approximate months from baseline
         (baseline = first visit in labels_dict for this RID)
      2. Find closest VISCODE by month difference
      3. If no date match possible, use latest available label
    """
    visits = labels_dict.get(str(rid), [])
    if not visits:
        return "UNKNOWN"

    # Try to estimate months from session date
    # Session folder format: YYYY-MM-DD_HH_MM_SS.0
    session_date = parse_session_folder_date(session_date_str)
    if session_date and len(visits) > 1:
        # Find baseline date from the scan list for this subject
        # We approximate: just pick the closest viscode by order
        # Since we can't know exact baseline date from CSV alone,
        # use a simpler approach: match by visit index
        pass

    # Fallback: return the latest known label for this RID
    # (most conservative: gives the diagnosis at last available visit)
    return visits[-1][2]


def match_aibl_label_by_visit_index(rid, visit_idx, total_visits, labels_dict):
    """
    Match label using visit ordering.
    visit_idx: 0-based index of this session among all sessions for the subject (sorted by date).
    """
    visits = labels_dict.get(str(rid), [])
    if not visits:
        return "UNKNOWN"

    # Map visit_idx to closest label entry
    if len(visits) == 1:
        return visits[0][2]

    # Scale visit_idx to label visits
    if total_visits <= 1:
        return visits[0][2]

    # Proportional mapping
    ratio = visit_idx / max(total_visits - 1, 1)
    label_idx = int(round(ratio * (len(visits) - 1)))
    label_idx = min(label_idx, len(visits) - 1)
    return visits[label_idx][2]


# ==============================================================================
# AIBL SCAN DISCOVERY
# ==============================================================================

def discover_aibl_scans(dataset_root):
    """
    Discover all AIBL scans.

    Structure:
      dataset_root/
        {RID}/
          MPRAGE_ADNI_confirmed/
            {date_time}/           e.g. 2008-03-28_10_09_20.0
              {ImageID}/           e.g. I266797 (variable name)
                *.dcm

    Returns list of dicts with keys:
      subject_id, session, input_dir, image_id
    """
    dataset_root = os.path.abspath(dataset_root)
    if not os.path.isdir(dataset_root):
        print(f"ERROR: dataset_root not found: {dataset_root}")
        return []

    out = []
    # List RID folders
    for rid in sorted(os.listdir(dataset_root)):
        rid_path = os.path.join(dataset_root, rid)
        if not os.path.isdir(rid_path):
            continue
        # Check if it looks like a numeric RID
        if not rid.isdigit():
            continue

        mod_path = os.path.join(rid_path, AIBL_MODALITY_FOLDER)
        if not os.path.isdir(mod_path):
            continue

        # List session date folders
        for session in sorted(os.listdir(mod_path)):
            session_path = os.path.join(mod_path, session)
            if not os.path.isdir(session_path):
                continue

            # Inside session folder, there's a variable ImageID subfolder
            for image_id in sorted(os.listdir(session_path)):
                image_id_path = os.path.join(session_path, image_id)
                if not os.path.isdir(image_id_path):
                    continue

                # Check for DICOM files
                has_dcm = any(
                    f.lower().endswith(".dcm")
                    for f in os.listdir(image_id_path)
                    if os.path.isfile(os.path.join(image_id_path, f))
                )
                if has_dcm:
                    out.append({
                        "subject_id": rid,
                        "session": session,
                        "image_id": image_id,
                        "input_dir": image_id_path,
                    })

    print(f"Discovered {len(out)} AIBL scans from {dataset_root}")
    return out


def attach_aibl_labels(scans, labels_dict):
    """
    Attach label to each scan based on RID and visit ordering.
    """
    # Group by subject to determine visit index
    by_subject = defaultdict(list)
    for sc in scans:
        by_subject[sc["subject_id"]].append(sc)

    for rid, subj_scans in by_subject.items():
        # Sort by session date
        subj_scans.sort(key=lambda x: x["session"])
        total_visits = len(subj_scans)
        for idx, sc in enumerate(subj_scans):
            sc["label"] = match_aibl_label_by_visit_index(
                rid, idx, total_visits, labels_dict
            )

    return scans


# ==============================================================================
# SCAN SELECTION (same logic as ADNI)
# ==============================================================================

def _pick_first_mid_last_scans(scans, max_before_thin=MAX_SCANS_BEFORE_THIN):
    scans = sorted(scans, key=lambda x: x.get("session", ""))
    n = len(scans)
    if n <= max_before_thin:
        return list(scans)
    mid_idx = (n - 1) // 2
    return [scans[i] for i in sorted({0, mid_idx, n - 1})]


def _pick_first_and_last_scans(scans):
    scans = sorted(scans, key=lambda x: x.get("session", ""))
    if len(scans) <= 2:
        return list(scans)
    return [scans[0], scans[-1]]


def filter_aibl_scans(scans, labels_dict):
    """MCI / UNKNOWN: first + last per subject."""
    attach_aibl_labels(scans, labels_dict)

    by_subject = defaultdict(list)
    for s in scans:
        by_subject[s["subject_id"]].append(s)

    kept = []
    three_point_n = first_last_n = 0

    for subj_scans in by_subject.values():
        three_point, first_last = [], []
        for sc in subj_scans:
            lbl = (sc.get("label") or "UNKNOWN").upper()
            if lbl in THREE_POINT_SAMPLE_LABELS:
                three_point.append(sc)
            else:
                first_last.append(sc)

        picked_tp = _pick_first_mid_last_scans(three_point)
        picked_fl = _pick_first_and_last_scans(first_last)
        kept.extend(picked_tp)
        kept.extend(picked_fl)
        three_point_n += len(picked_tp)
        first_last_n += len(picked_fl)

    kept.sort(key=lambda x: (x["subject_id"], x.get("session", "")))
    return kept, {"three_point": three_point_n, "first_last": first_last_n}


# ==============================================================================
# HD-BET & EXTRACTION (same as ADNI pipeline)
# ==============================================================================

def _find_stripped_nifti(out_dir, nifti_name):
    base = nifti_name.replace(".nii.gz", "").replace(".nii", "")
    for path in (
        os.path.join(out_dir, nifti_name),
        os.path.join(out_dir, f"{base}.nii.gz"),
        os.path.join(out_dir, f"{base}_bet.nii.gz"),
    ):
        if os.path.isfile(path):
            return path
    return None


def _skull_strip_hdbet_batch(in_dir, out_dir):
    cmd = ["hd-bet", "-i", in_dir, "-o", out_dir, "-device", HD_BET_DEVICE, "--disable_tta"]
    rc, captured = _stream_subprocess(cmd, cwd=None, prefix="hd-bet", timeout=None)
    if rc != 0:
        tail = "\n".join(captured.splitlines()[-8:]) if captured else ""
        return False, f"hd-bet rc={rc} | {tail[:1200]}"
    return True, ""


def _skull_strip_results(in_dir, out_dir, prep, batch_len):
    """HD-BET batch → dict idx -> (stripped_path, error)."""
    results = {}
    pending = []
    for idx in range(batch_len):
        nifti_name, prep_err = prep.get(idx, ("", "missing"))
        if prep_err:
            results[idx] = (None, prep_err)
        else:
            pending.append((idx, nifti_name))
    if not pending:
        return results
    ok, err = _skull_strip_hdbet_batch(in_dir, out_dir)
    if not ok:
        for idx, _ in pending:
            results[idx] = (None, err or "hd-bet failed")
        return results
    for idx, nifti_name in pending:
        stripped = _find_stripped_nifti(out_dir, nifti_name)
        results[idx] = (stripped, None) if stripped else (None, "stripped file missing after hd-bet")
    return results


def _extract_views_from_stripped(stripped_path, output_dir):
    volume = sitk.ReadImage(stripped_path)
    volume_np = sitk.GetArrayFromImage(volume)
    os.makedirs(output_dir, exist_ok=True)
    total_slices = 0
    gm_map = wm_map = csf_map = None
    if EXTRACT_GM:
        gm_map, wm_map, csf_map = tissue_segment_gmm(
            volume_np, n_samples=TISSUE_GMM_SAMPLES, sigma=TISSUE_GMM_SIGMA,
        )

    def _do_view(name, ax, vol_np, gm_vol=None, wm_vol=None, csf_vol=None):
        nonlocal total_slices
        d = os.path.join(output_dir, name)
        os.makedirs(d, exist_ok=True)
        idxs = select_anatomical_slices(vol_np, ax, NUM_SLICES, name, spacing_mm=SPACING_MM)
        for i, idx in enumerate(idxs):
            sl = extract_slice_np(vol_np, ax, idx)
            out_png = os.path.join(d, f"{i:02d}.png")
            process_and_save_slice(sl, out_png, TARGET_SIZE, SLICE_CHANNELS)
            if EXTRACT_GM and gm_vol is not None:
                process_and_save_gm_slice(
                    extract_slice_np(gm_vol, ax, idx),
                    extract_slice_np(wm_vol, ax, idx),
                    extract_slice_np(csf_vol, ax, idx),
                    out_png, TARGET_SIZE, slice_sigma_mm=TISSUE_SLICE_SIGMA_MM,
                )
            total_slices += 1

    _do_view("axial", 0, volume_np, gm_map, wm_map, csf_map)
    _do_view("sagittalAD", 2, volume_np, gm_map, wm_map, csf_map)
    _do_view("oblique_coronal", 1, volume_np, gm_map, wm_map, csf_map)

    # ── Oblique coronal perpendicular to hippocampal long axis (~25° tilt) ──
    # Rotate volume around L-R axis (X axis in RAS) by 25° so that coronal
    # slices become approximately perpendicular to the hippocampal long axis.
    vol_hippo = _reslice_oblique_hippocampal(volume_np, angle_deg=25.0)
    gm_hippo = wm_hippo = csf_hippo = None
    if EXTRACT_GM and gm_map is not None:
        gm_hippo = _reslice_oblique_hippocampal(gm_map, angle_deg=25.0)
        wm_hippo = _reslice_oblique_hippocampal(wm_map, angle_deg=25.0)
        csf_hippo = _reslice_oblique_hippocampal(csf_map, angle_deg=25.0)
    _do_view("oblique_coronal_hippo", 1, vol_hippo, gm_hippo, wm_hippo, csf_hippo)
    del vol_hippo, gm_hippo, wm_hippo, csf_hippo

    del volume_np, gm_map, wm_map, csf_map, volume
    gc.collect()
    return total_slices


def _prepare_nifti(subject_info, staging_dir, batch_idx):
    nifti_name = f"scan_{batch_idx:04d}.nii.gz"
    nifti_path = os.path.join(staging_dir, nifti_name)
    input_dir = subject_info["input_dir"]
    try:
        dicom_dir = None
        for dirpath, _, filenames in os.walk(input_dir):
            for f in filenames:
                if f.lower().endswith(".dcm"):
                    dicom_dir = dirpath
                    break
            if dicom_dir:
                break
        if not dicom_dir:
            return nifti_name, f"No DICOM in {input_dir}"

        tmp_dcm = None
        read_dir = dicom_dir
        if dicom_dir.startswith("/mnt/"):
            tmp_dcm = tempfile.mkdtemp(prefix="dcm_")
            for fn in os.listdir(dicom_dir):
                if fn.lower().endswith(".dcm"):
                    shutil.copy2(os.path.join(dicom_dir, fn), os.path.join(tmp_dcm, fn))
            read_dir = tmp_dcm

        try:
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(read_dir)
            if not series_ids:
                return nifti_name, f"No Series ID in {read_dir}"
            all_files = [sitk.ImageSeriesReader.GetGDCMSeriesFileNames(read_dir, sid) for sid in series_ids]
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(max(all_files, key=len))
            vol = reader.Execute()
            vol = sitk.DICOMOrient(vol, "RAS")
            vol = resample_image_to_1mm(vol)
            sitk.WriteImage(vol, nifti_path)
            del vol
            gc.collect()
            return nifti_name, None
        finally:
            if tmp_dcm:
                shutil.rmtree(tmp_dcm, ignore_errors=True)
    except Exception as e:
        return nifti_name, str(e)


def _stage3_worker(subject_info, stripped_path):
    log_row = {
        "ScanID": subject_info.get("scan_id", ""),
        "DatasetTag": subject_info.get("dataset_tag", ""),
        "SubjectID": subject_info.get("subject_id", ""),
        "Session": subject_info.get("session", ""),
        "ImageID": subject_info.get("image_id", ""),
        "Label": subject_info.get("label", ""),
        "Slices_Extracted": 0,
        "Status": "FAILED",
        "Error": "",
        "OutputDir": "",
    }
    output_dir = subject_info["output_dir"]
    use_tmp = output_dir.startswith("/mnt/")
    tmp_out = tempfile.mkdtemp(prefix="s3_") if use_tmp else None
    actual_out = tmp_out if use_tmp else output_dir
    try:
        n = _extract_views_from_stripped(stripped_path, actual_out)
        if use_tmp and tmp_out:
            os.makedirs(output_dir, exist_ok=True)
            for item in os.listdir(actual_out):
                src = os.path.join(actual_out, item)
                dst = os.path.join(output_dir, item)
                if os.path.isdir(src):
                    if os.path.exists(dst):
                        shutil.rmtree(dst, ignore_errors=True)
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
        log_row["Status"] = "SUCCESS"
        log_row["Slices_Extracted"] = n
        log_row["OutputDir"] = output_dir
    except Exception as e:
        log_row["Error"] = str(e)
    finally:
        if tmp_out and os.path.isdir(tmp_out):
            shutil.rmtree(tmp_out, ignore_errors=True)
    return log_row


# ==============================================================================
# CHECKPOINT
# ==============================================================================

def parse_session_folder_date(s):
    """Parse date from AIBL session folder: YYYY-MM-DD_HH_MM_SS.0"""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(s))
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
    except ValueError:
        return None


def load_checkpoint(log_path):
    done = set()
    if not os.path.isfile(log_path):
        return done
    try:
        with open(log_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Status") == "SUCCESS":
                    sid = (row.get("ScanID") or "").strip()
                    if sid:
                        done.add(sid)
    except Exception:
        pass
    return done


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="MRI preprocessing v3 for AIBL")
    parser.add_argument("--dataset_root", required=True,
                        help="Path to AIBL root (contains RID folders, e.g. /content/aibl/AIBL)")
    parser.add_argument("--output_root", default=None,
                        help="Output directory (default: sibling 'preprocess' folder)")
    parser.add_argument("--label_csv", required=True,
                        help="Path to aibl_pdxconv CSV with DXCURREN labels")
    args = parser.parse_args()

    output_root = args.output_root or os.path.join(
        os.path.dirname(os.path.abspath(args.dataset_root)), "preprocess"
    )
    os.makedirs(output_root, exist_ok=True)
    log_path = os.path.join(output_root, "preprocessing_log.csv")
    dataset_tag = "AIBL"

    # Load labels
    labels_dict = load_aibl_labels(args.label_csv)
    total_subjects_with_labels = len(labels_dict)
    total_visits = sum(len(v) for v in labels_dict.values())
    print(f"Loaded AIBL labels: {total_subjects_with_labels} subjects, {total_visits} visits")

    # Discover scans
    scans = discover_aibl_scans(args.dataset_root)
    if not scans:
        print("No scans found. Check --dataset_root path.")
        return

    # Filter scans
    scans, pick_stats = filter_aibl_scans(scans, labels_dict)
    print(
        f"Selected {len(scans)} scans "
        f"(three_point={pick_stats['three_point']}; first+last={pick_stats['first_last']})"
    )

    # Label distribution
    label_counts = defaultdict(int)
    for sc in scans:
        label_counts[sc.get("label", "UNKNOWN")] += 1
    print(f"Label distribution: {dict(label_counts)}")

    # Checkpoint
    done = set() if FORCE else load_checkpoint(log_path)
    todo = []
    for sc in scans:
        # Output folder: AIBL/{RID}_{session}_{image_id}
        folder_name = f"{sc['subject_id']}_{sc['session'].replace('/', '_')}_{sc['image_id']}"
        scan_id = f"{dataset_tag}/{folder_name}"
        if scan_id in done:
            continue
        sc["scan_id"] = scan_id
        sc["dataset_tag"] = dataset_tag
        sc["output_dir"] = os.path.join(output_root, dataset_tag, folder_name)
        todo.append(sc)

    total = len(todo)
    if total == 0:
        print("Nothing to process.")
        return

    print(
        f"Processing {total} scans | hd-bet({HD_BET_DEVICE}) | "
        f"anatomical→top{NUM_SLICES} entropy/view | "
        f"batch={BATCH_SIZE} workers={NUM_WORKERS} gm={EXTRACT_GM} force={FORCE}"
    )
    print(f"Output: {output_root}")
    print("=" * 70)

    fieldnames = [
        "ScanID", "DatasetTag", "SubjectID", "Session", "ImageID",
        "Label", "Slices_Extracted", "Status", "Error", "OutputDir",
    ]
    ctx = mp.get_context("spawn")
    ok_count = err_count = 0

    with open(log_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        if os.path.getsize(log_path) == 0:
            writer.writeheader()

        with tqdm(total=total, desc="Processing AIBL", unit="scan", dynamic_ncols=True) as pbar:
            for b_start in range(0, total, BATCH_SIZE):
                batch = todo[b_start:b_start + BATCH_SIZE]
                b_len = len(batch)
                staging = tempfile.mkdtemp(prefix="aibl_batch_")
                in_dir = os.path.join(staging, "in")
                out_dir = os.path.join(staging, "out")
                os.makedirs(in_dir)
                os.makedirs(out_dir)

                # Stage 1: DICOM → NIfTI
                prep = {}
                with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as pool:
                    futs = {pool.submit(_prepare_nifti, batch[i], in_dir, i): i for i in range(b_len)}
                    for fut in as_completed(futs):
                        idx = futs[fut]
                        try:
                            prep[idx] = fut.result()
                        except Exception as e:
                            prep[idx] = (f"scan_{idx:04d}.nii.gz", str(e))

                ready = sum(1 for _, err in prep.values() if err is None)
                tqdm.write(f"  Batch {b_start // BATCH_SIZE + 1}: {ready}/{b_len} NIfTIs → hd-bet")

                # Stage 2: Skull stripping
                strip_results = _skull_strip_results(in_dir, out_dir, prep, b_len) if ready > 0 else {}

                # Stage 3: Extract views
                with ThreadPoolExecutor(max_workers=min(NUM_WORKERS, 3)) as pool:
                    futs3 = {}
                    for idx in range(b_len):
                        _, prep_err = prep.get(idx, ("", "missing"))
                        s = batch[idx]
                        stripped, strip_err = strip_results.get(idx, (None, None))
                        err_msg = prep_err or strip_err
                        if err_msg or not stripped:
                            row = {
                                "ScanID": s["scan_id"], "SubjectID": s["subject_id"],
                                "Status": "FAILED", "Error": err_msg or "skull strip failed",
                            }
                            writer.writerow(row)
                            csvfile.flush()
                            err_count += 1
                            pbar.update(1)
                            continue
                        futs3[pool.submit(_stage3_worker, s, stripped)] = s

                    for fut in as_completed(futs3):
                        try:
                            row = fut.result()
                        except Exception as ex:
                            s = futs3[fut]
                            row = {"ScanID": s["scan_id"], "SubjectID": s["subject_id"],
                                   "Status": "FAILED", "Error": str(ex)}
                        writer.writerow(row)
                        csvfile.flush()
                        if row.get("Status") == "SUCCESS":
                            ok_count += 1
                        else:
                            err_count += 1
                        pbar.set_postfix(ok=ok_count, err=err_count)
                        pbar.update(1)

                shutil.rmtree(staging, ignore_errors=True)

    print(f"\n{'='*70}")
    print(f"Done! OK={ok_count}, ERR={err_count}")
    print(f"Output: {output_root}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
