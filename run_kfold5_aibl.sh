#!/bin/bash
# =============================================================================
# 5-Fold Cross-Validation: AIBL 3-class (CN vs MCI vs AD)
# Fine-tune from ADNI 4-class pretrained checkpoints
# mamba2vision_T2 (3 views) + HTFV fusion
# =============================================================================
#
# Strategy: Use ADNI 4-class best checkpoints as --initial-checkpoint
#           Fine-tune on AIBL 3-class (CN, MCI, AD)
#           ADNI EMCI+LMCI knowledge transfers to AIBL MCI
#
# Pipeline per fold:
#   1. Fine-tune axial from ADNI pretrained (60 epochs, lower lr)
#   2. Fine-tune oblique_coronal from ADNI pretrained (60 epochs)
#   3. Fine-tune sagittal from ADNI pretrained (60 epochs)
#   4. Train HTFV fusion with frozen encoders (20 epochs)
#   5. Evaluate HTFV + each view on test fold
#
# Run from: /mnt/c/Users/dangnk/Desktop/tapchi/dataset
# Env: conda activate adni
# =============================================================================

set -e

PREPROCESS_ROOT="./aibl/preprocess"
KFOLD_DIR="./aibl/preprocess/kfold5"
OUTPUT_BASE="../output/train/kfold5_aibl"
NUM_FOLDS=5

# ADNI 4-class pretrained checkpoints (use fold_0 as source)
ADNI_AXIAL_CKPT="../output/train/kfold5/fold_0/axial_gm/20260604-003728-mamba2vision_T2-224/model_best.pth.tar"
ADNI_OBLIQUE_CKPT="../output/train/kfold5/fold_0/oblique_coronal_gm/20260604-054107-mamba2vision_T2-224/model_best.pth.tar"
ADNI_SAGITTAL_CKPT="../output/train/kfold5/fold_0/sagittal_gm/20260604-104357-mamba2vision_T2-224/model_best.pth.tar"

# ─── Step 0: Setup ───
echo "=========================================="
echo "Step 0: AIBL 3-class (fine-tune from ADNI)"
echo "=========================================="

# Create raw/AIBL symlink for dataset loader
if [ ! -e "./aibl/preprocess/raw/AIBL" ]; then
  mkdir -p ./aibl/preprocess/raw
  ln -s ../AIBL ./aibl/preprocess/raw/AIBL
  echo "Created: ./aibl/preprocess/raw/AIBL -> ../AIBL"
fi

# Create splits if not exist (cap CN scans for class balance)
MAX_CN_SCANS=${MAX_CN_SCANS:-0}
if [ "${RECREATE_SPLITS:-0}" = "1" ]; then
  if [ "$MAX_CN_SCANS" = "0" ]; then
    echo "RECREATE_SPLITS=1: regenerating splits (all CN scans)"
  else
    echo "RECREATE_SPLITS=1: removing ${KFOLD_DIR} (max CN scans=${MAX_CN_SCANS})"
  fi
  rm -rf "$KFOLD_DIR"
fi
if [ ! -d "$KFOLD_DIR" ] || [ ! -f "${KFOLD_DIR}/fold_0.json" ]; then
  python create_aibl_splits.py \
    --preprocess-root $PREPROCESS_ROOT \
    --output-dir ./aibl/preprocess \
    --k $NUM_FOLDS \
    --seed 42 \
    --max-cn-scans $MAX_CN_SCANS
fi

# ─── Loop over folds ───
START_FOLD=${START_FOLD:-0}

for FOLD in $(seq $START_FOLD $((NUM_FOLDS - 1))); do
  echo ""
  echo "=========================================="
  echo "FOLD $FOLD / $((NUM_FOLDS - 1))  [AIBL 3-class, ADNI pretrained]"
  echo "=========================================="

  SPLIT_JSON="${KFOLD_DIR}/fold_${FOLD}.json"
  FOLD_OUT="${OUTPUT_BASE}/fold_${FOLD}"

  # ─── Step 1: Fine-tune Axial ───
  echo "[Fold $FOLD] Fine-tuning Axial from ADNI pretrained (60 epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view axial \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 3 \
    --class 3 \
    --initial-checkpoint $ADNI_AXIAL_CKPT \
    --input-size 3 224 224 \
    --batch-size 156 \
    --validation-batch-size 112 \
    --lr 2e-5 \
    --warmup-epochs 5 \
    --epochs 60 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --class-weight effective \
    --output ${FOLD_OUT}/axial_gm \
    --tag fold${FOLD}

  # ─── Step 2: Fine-tune Oblique Coronal ───
  echo "[Fold $FOLD] Fine-tuning Oblique Coronal from ADNI pretrained (60 epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view oblique_coronal \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 3 \
    --class 3 \
    --initial-checkpoint $ADNI_OBLIQUE_CKPT \
    --input-size 3 224 224 \
    --batch-size 156 \
    --validation-batch-size 112 \
    --lr 2e-5 \
    --warmup-epochs 5 \
    --epochs 60 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --class-weight effective \
    --output ${FOLD_OUT}/oblique_coronal_gm \
    --tag fold${FOLD}

  # ─── Step 3: Fine-tune Sagittal ───
  echo "[Fold $FOLD] Fine-tuning Sagittal from ADNI pretrained (60 epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view sagittal \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 3 \
    --class 3 \
    --initial-checkpoint $ADNI_SAGITTAL_CKPT \
    --input-size 3 224 224 \
    --batch-size 156 \
    --validation-batch-size 112 \
    --lr 2e-5 \
    --warmup-epochs 5 \
    --epochs 60 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --class-weight effective \
    --output ${FOLD_OUT}/sagittal_gm \
    --tag fold${FOLD}

  # ─── Find best checkpoints ───
  AXIAL_CKPT=$(find ${FOLD_OUT}/axial_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  OBLIQUE_CKPT=$(find ${FOLD_OUT}/oblique_coronal_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  SAGITTAL_CKPT=$(find ${FOLD_OUT}/sagittal_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)

  if [ -z "$AXIAL_CKPT" ]; then
    AXIAL_CKPT=$(find ${FOLD_OUT}/axial_gm/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi
  if [ -z "$OBLIQUE_CKPT" ]; then
    OBLIQUE_CKPT=$(find ${FOLD_OUT}/oblique_coronal_gm/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi
  if [ -z "$SAGITTAL_CKPT" ]; then
    SAGITTAL_CKPT=$(find ${FOLD_OUT}/sagittal_gm/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi

  echo "[Fold $FOLD] Axial ckpt: $AXIAL_CKPT"
  echo "[Fold $FOLD] Oblique ckpt: $OBLIQUE_CKPT"
  echo "[Fold $FOLD] Sagittal ckpt: $SAGITTAL_CKPT"

  # ─── Step 4: Train HTFV Fusion (12 epochs, frozen encoders) ───
  echo "[Fold $FOLD] Training HTFV fusion (12 epochs, frozen encoders)..."
  python mamba2vision/train.py \
    --triview \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names axial,oblique_coronal,sagittal \
    --model htfv_mamba2_vision_t2 \
    --num-classes 3 \
    --class 3 \
    --input-size 3 224 224 \
    --batch-size 12 \
    --validation-batch-size 8 \
    --encoder-chunk-size 4 \
    --axial-ckpt $AXIAL_CKPT \
    --oblique-ckpt $OBLIQUE_CKPT \
    --sagittal-ckpt $SAGITTAL_CKPT \
    --freeze-htfv-encoders \
    --lr 5e-4 \
    --warmup-epochs 2 \
    --epochs 8 \
    --cooldown-epochs 2 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --val-split val \
    --slice-fea-mode mamba2 \
    --slice-mamba2-depth 2 \
    --output ${FOLD_OUT}/htfv_gm_frozen \
    --tag fold${FOLD}

  # ─── Step 5: Evaluate HTFV ───
  HTFV_CKPT=$(find ${FOLD_OUT}/htfv_gm_frozen/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  if [ -z "$HTFV_CKPT" ]; then
    HTFV_CKPT=$(find ${FOLD_OUT}/htfv_gm_frozen/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi
  echo "[Fold $FOLD] HTFV ckpt: $HTFV_CKPT"

  echo "[Fold $FOLD] Evaluating HTFV..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $HTFV_CKPT \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names axial,oblique_coronal,sagittal \
    --num-classes 3 \
    --class-names CN,MCI,AD \
    --batch-size 4 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_htfv

  # ─── Step 6: Evaluate each view ───
  echo "[Fold $FOLD] Evaluating Axial..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $AXIAL_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names axial \
    --num-classes 3 \
    --class-names CN,MCI,AD \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_axial

  echo "[Fold $FOLD] Evaluating Oblique Coronal..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $OBLIQUE_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names oblique_coronal \
    --num-classes 3 \
    --class-names CN,MCI,AD \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_oblique_coronal

  echo "[Fold $FOLD] Evaluating Sagittal..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $SAGITTAL_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names sagittal \
    --num-classes 3 \
    --class-names CN,MCI,AD \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_sagittal

  echo "[Fold $FOLD] Done!"
done

# ─── Aggregate ───
echo ""
echo "=========================================="
echo "Aggregating K-Fold results..."
echo "=========================================="
python aggregate_kfold_results.py \
  --results-dir $OUTPUT_BASE \
  --k $NUM_FOLDS \
  --output-dir ${OUTPUT_BASE}/summary

echo ""
echo "All done! AIBL 3-class (ADNI pretrained) results in ${OUTPUT_BASE}/summary/"
