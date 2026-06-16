#!/usr/bin/env python3
"""
MRI preprocessing v3: DICOM → HD-BET → 3 views × top-10 entropy slices → PNG (+ GM).

Slice selection (anatomical window + entropy, giống improved_preprocessing.py):
  find_brain_center → cửa sổ mm theo view → top 10 entropy → 00.png … 09.png

Views: axial, oblique_coronal, sagittalAD.

Scan selection:
  labels → first + last / subject



Usage:
  python improved_preprocessing_v3.py \\
    --dataset_root /mnt/c/.../adni1/raw \\
    --output_root /mnt/c/.../adni1/preprocess \\
    --inventory_csv /mnt/c/.../review-adni1-go_4_20_2026.csv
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

# ==============================================================================
# RUN CONFIG
# ==============================================================================
FORCE = True  # True = chạy lại cả scan đã SUCCESS trong log
NUM_SLICES = 20  # export / view → 00.png … 19.png
SPACING_MM = 1.0  # volume resampled 1 mm RAS
HD_BET_DEVICE = "cuda"  # cuda | cpu
NUM_WORKERS = 4
BATCH_SIZE = 30
TARGET_SIZE = (224, 224)
SLICE_CHANNELS = 3
EXTRACT_GM = True
TISSUE_GMM_SAMPLES = 300000
TISSUE_GMM_SIGMA = 0.0
TISSUE_SLICE_SIGMA_MM = 1.0

THREE_POINT_SAMPLE_LABELS = frozenset({"CN", "AD", "EMCI", "LMCI"})
MAX_SCANS_BEFORE_THIN = 3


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
    Window offsets/mm aligned with improved_preprocessing.py.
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
        # After ~25° rotation, hippocampus centered in coronal plane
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
    Reslice volume by rotating around L-R axis (X in RAS) so coronal slices
    become approximately perpendicular to the hippocampal long axis (~25°).

    Volume shape = (Z, Y, X) in RAS. Rotation in Z-Y plane.
    """
    from scipy.ndimage import affine_transform

    angle_rad = np.deg2rad(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    nz, ny, nx = volume_np.shape

    # Rotation matrix in Z-Y plane (around X axis)
    rot_matrix = np.array([
        [cos_a,  sin_a, 0],
        [-sin_a, cos_a, 0],
        [0,      0,     1],
    ], dtype=np.float64)

    # Compute output size
    corners = np.array([
        [0, 0, 0], [nz, 0, 0], [0, ny, 0], [0, 0, nx],
        [nz, ny, 0], [nz, 0, nx], [0, ny, nx], [nz, ny, nx],
    ], dtype=np.float64)
    center = np.array([nz / 2.0, ny / 2.0, nx / 2.0])
    rotated_corners = (corners - center) @ rot_matrix.T + center
    out_shape = np.ceil(rotated_corners.max(axis=0) - rotated_corners.min(axis=0)).astype(int)

    out_center = out_shape / 2.0
    offset = center - rot_matrix @ out_center

    rotated = affine_transform(
        volume_np.astype(np.float32),
        rot_matrix,
        offset=offset,
        output_shape=tuple(out_shape),
        order=1,
        mode='constant',
        cval=0.0,
    )
    return rotated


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

    # Oblique coronal perpendicular to hippocampal long axis (~25° tilt around L-R)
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
        "ImageDataID": subject_info.get("image_data_id", ""),
        "Split": subject_info.get("split", ""),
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


def parse_session_folder_date(s):
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(s))
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
    except ValueError:
        return None


def parse_adni_acq_date(s):
    s = (s or "").strip().strip('"')
    if not s:
        return None
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def normalize_inventory_row(row):
    out = {}
    for k, v in row.items():
        nk = (k or "").strip().lstrip("\ufeff").strip('"')
        out[nk] = (v or "").strip().strip('"') if isinstance(v, str) else v
    return out


def load_adni_inventory(csv_path):
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(normalize_inventory_row(row))
    return rows


def inventory_label_from_row(row):
    grp = (row.get("Group") or "").strip()
    return grp if grp else "UNKNOWN"


def match_inventory_for_scan(subject_id, session_date, inventory_rows):
    if not inventory_rows:
        return {}
    sid = subject_id.strip()
    if session_date:
        for row in inventory_rows:
            if row.get("Subject", "").strip() != sid:
                continue
            ad = parse_adni_acq_date(row.get("Acq Date", ""))
            if ad == session_date:
                return row
    for row in inventory_rows:
        if row.get("Subject", "").strip() == sid:
            return row
    return {}


DEFAULT_MODALITY_FOLDERS = ("MPRAGE", "Accelerated_Sagittal_MPRAGE", "MPRAGE_ADNI_confirmed")


def discover_scans(dataset_root, cohort_folder="ADNI"):
    cohort = os.path.join(os.path.abspath(dataset_root), cohort_folder)
    if not os.path.isdir(cohort):
        return []
    out = []
    for subject_id in sorted(os.listdir(cohort)):
        subj_dir = os.path.join(cohort, subject_id)
        if not os.path.isdir(subj_dir):
            continue
        for mod in DEFAULT_MODALITY_FOLDERS:
            mod_path = os.path.join(subj_dir, mod)
            if not os.path.isdir(mod_path):
                continue
            for session in sorted(os.listdir(mod_path)):
                session_path = os.path.join(mod_path, session)
                if not os.path.isdir(session_path):
                    continue
                has_dcm = any(
                    f.lower().endswith(".dcm")
                    for f in os.listdir(session_path)
                    if os.path.isfile(os.path.join(session_path, f))
                )
                if has_dcm:
                    out.append({"subject_id": subject_id, "session": session, "input_dir": session_path})
                else:
                    for sub in sorted(os.listdir(session_path)):
                        nested = os.path.join(session_path, sub)
                        if os.path.isdir(nested):
                            out.append({
                                "subject_id": subject_id,
                                "session": f"{session}/{sub}",
                                "input_dir": nested,
                            })
    return out


def attach_scan_labels(scans, inventory_rows):
    for sc in scans:
        d = parse_session_folder_date(sc["session"].split("/")[0])
        m = match_inventory_for_scan(sc["subject_id"], d, inventory_rows)
        sc["label"] = inventory_label_from_row(m)
    return scans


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


def filter_scans_for_preprocessing(scans, inventory_rows=None):
    """
    Tất cả labels: chỉ giữ first + last scan per subject.
    """
    from collections import defaultdict

    if inventory_rows:
        attach_scan_labels(scans, inventory_rows)

    by_subject = defaultdict(list)
    for s in scans:
        by_subject[s["subject_id"]].append(s)

    kept = []
    for subj_scans in by_subject.values():
        picked = _pick_first_and_last_scans(subj_scans)
        kept.extend(picked)

    kept.sort(key=lambda x: (x["subject_id"], x.get("session", "")))
    return kept, {"first_last": len(kept), "three_point": 0}


def filter_first_and_last_scans(scans):
    """Deprecated alias — dùng filter_scans_for_preprocessing."""
    out, _ = filter_scans_for_preprocessing(scans)
    return out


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


def main():
    parser = argparse.ArgumentParser(description="MRI preprocessing v3")
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--inventory_csv", default=None)
    parser.add_argument("--labels", default=None,
                        help="Comma-separated labels to keep (e.g. CN,EMCI,LMCI,AD). Default: all.")
    args = parser.parse_args()

    output_root = args.output_root or os.path.join(os.path.dirname(args.dataset_root), "preprocess")
    os.makedirs(output_root, exist_ok=True)
    log_path = os.path.join(output_root, "preprocessing_log.csv")
    dataset_tag = os.path.basename(os.path.normpath(args.dataset_root))

    inv = []
    if args.inventory_csv and os.path.isfile(args.inventory_csv):
        inv = load_adni_inventory(args.inventory_csv)
        print(f"Loaded {len(inv)} inventory rows")

    scans = discover_scans(args.dataset_root)
    scans, pick_stats = filter_scans_for_preprocessing(scans, inventory_rows=inv)
    print(f"Selected {len(scans)} scans (first+last per subject)")

    done = set() if FORCE else load_checkpoint(log_path)
    allowed_labels = None
    if args.labels:
        allowed_labels = set(l.strip().upper() for l in args.labels.split(","))
        print(f"Label filter: {sorted(allowed_labels)}")
    todo = []
    for sc in scans:
        folder_name = f"{sc['subject_id']}_{sc['session'].replace('/', '_')}"
        scan_id = f"{dataset_tag}/{folder_name}"
        if scan_id in done:
            continue
        d = parse_session_folder_date(sc["session"].split("/")[0])
        m = match_inventory_for_scan(sc["subject_id"], d, inv)
        sc["label"] = inventory_label_from_row(m)
        if allowed_labels and sc["label"].upper() not in allowed_labels:
            continue
        sc["scan_id"] = scan_id
        sc["dataset_tag"] = dataset_tag
        sc["output_dir"] = os.path.join(output_root, dataset_tag, folder_name)
        sc["image_data_id"] = (m.get("Image Data ID") or "").strip()
        sc["split"] = ""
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
        "ScanID", "DatasetTag", "SubjectID", "Session", "ImageDataID",
        "Split", "Label", "Slices_Extracted", "Status", "Error", "OutputDir",
    ]
    ctx = mp.get_context("spawn")
    ok_count = err_count = 0

    with open(log_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        if os.path.getsize(log_path) == 0:
            writer.writeheader()

        with tqdm(total=total, desc="Processing", unit="scan", dynamic_ncols=True) as pbar:
            for b_start in range(0, total, BATCH_SIZE):
                batch = todo[b_start:b_start + BATCH_SIZE]
                b_len = len(batch)
                staging = tempfile.mkdtemp(prefix="batch_")
                in_dir = os.path.join(staging, "in")
                out_dir = os.path.join(staging, "out")
                os.makedirs(in_dir)
                os.makedirs(out_dir)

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

                strip_results = _skull_strip_results(in_dir, out_dir, prep, b_len) if ready > 0 else {}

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

    print(f"\n{'='*70}\nDone! OK={ok_count}, ERR={err_count}\nOutput: {output_root}\nLog: {log_path}")


if __name__ == "__main__":
    main()
