# HTFV-Mamba2Attention

Official source code for:

> **HTFV-Mamba2Attention: Four-stage Alzheimer's Disease Classification with a Mamba2 and Attention Hybrid Model on Multi-View MR**

This repository implements a hierarchical **tri-view fusion** pipeline for Alzheimer's disease (AD) classification from structural MRI. The model combines **Mamba2** state-space blocks with **attention** modules (channel/spatial/HBA) to model slice-level and view-level dependencies, then fuses **axial**, **oblique coronal (hippocampal)**, and **sagittal** gray-matter (GM) views for scan-level prediction.

---

## Overview

### Four-stage clinical classification

The experiments are organized as a **four-stage** diagnostic workflow:

| Stage | Task | Classes | Dataset | Script |
|-------|------|---------|---------|--------|
| 1 | Fine-grained AD staging | CN, EMCI, LMCI, AD (4-class) | ADNI2 + ADNI3 | `run_kfold5_v2.sh` |
| 2 | MCI subtype discrimination | EMCI vs LMCI (binary) | ADNI1 + ADNI2 + ADNI3 | `run_kfold5_emci_lmci.sh` |
| 3 | External validation | CN, MCI, AD (3-class) | AIBL (fine-tuned from ADNI) | `run_kfold5_aibl.sh` |

Each stage uses the same backbone architecture (`mamba2vision_T2`) per view, followed by **HTFV** (`htfv_mamba2_vision_t2`) fusion with frozen view encoders.

### Model architecture (HTFV-Mamba2Vision)

```
DICOM volume
    → preprocessing (HD-BET, 1 mm RAS, GM extraction)
    → 3 anatomical views × top-N entropy slices (224×224 PNG)
    → per-view MambaVision-T2 encoder (stage-4 feature maps)
    → SliceMamba2FEA (cross-slice Mamba2 + attention)
    → MFFModule (multi-view feature fusion)
    → ViewMambaFusion (Mamba2 over 3 view tokens)
    → classifier
```

### Training pipeline (per fold)

Every k-fold script follows the same 4-step recipe:

1. **Train axial** encoder (`mamba2vision_T2`, GM tissue)
2. **Train coronal** encoder
3. **Train sagittal** encoder
4. **Train HTFV fusion** with `--freeze-htfv-encoders` (load best checkpoints from steps 1–3)
5. **Evaluate** HTFV and each single-view branch; aggregate metrics across folds

---

## Repository structure

```
code/
├── preprocess/
│   ├── improved_preprocessing_v3.py      # ADNI: DICOM → 3 views × slices → PNG (+ GM)
│   └── improved_preprocessing_v3_abil.py # AIBL preprocessing
├── model/
│   ├── train.py                          # Training entry point
│   ├── evaluate_test.py                  # Test metrics + confusion matrix
│   ├── evaluate_metrics.py               # Extended evaluation utilities
│   ├── visualization_cam.py              # Grad-CAM / attention visualization
│   ├── gradcam_htfv_branches.py
│   ├── class_map3.txt                    # CN, MCI, AD
│   ├── class_map4.txt                    # CN, EMCI, LMCI, AD
│   ├── models/
│   │   ├── mamba2vision.py
│   │   ├── HTFVMamba2Vision.py
│   │   └── fusion_modules.py
│   ├── utils/                            # Datasets, loaders, manifests
│   └── scheduler/
├── run_kfold5_v2.sh                      # ADNI 4-class (CN/EMCI/LMCI/AD)
├── run_kfold5_emci_lmci.sh               # EMCI vs LMCI binary
└── run_kfold5_aibl.sh                    # AIBL 3-class external validation
```

> **Note:** Shell scripts call `python mamba2vision/train.py`. When running locally, either symlink `model/` → `mamba2vision/` inside your dataset working directory, or invoke `python model/train.py` with the same arguments.

---

## Preprocessing

* ADNI (`preprocess/improved_preprocessing_v3.py`)

* AIBL (`preprocess/improved_preprocessing_v3_abil.py`)

### Preprocessed output layout

```
preprocess/
└── raw/
    └── {SubjectID}/
        └── {Session}/
            └── {ScanID}/
                ├── axial/gm/00.png … 19.png
                ├── oblique_coronal/gm/…
                └── sagittal/gm/…
```

## Citation

If you use this code, please cite our paper:

```bibtex
@article{htfv_mamba2attention,
  title   = {HTFV-Mamba2Attention: Four-stage Alzheimer's Disease Classification with a Mamba2 and Attention Hybrid Model on Multi-View MR},
  author  = {},
  journal = {},
  year    = {2026}
}
```

*(Fill in author list, venue, and DOI when available.)*

---

## Acknowledgements

- **MambaVision** backbone adapted from NVIDIA MambaVision ([`mamba2vision.py`](model/models/mamba2vision.py)).
- **HD-BET** for skull stripping (MIC-DKFZ).
- **ADNI** and **AIBL** datasets for data access (subject to their respective data-use agreements).

