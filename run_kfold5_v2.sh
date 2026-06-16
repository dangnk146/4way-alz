#!/bin/bash
# =============================================================================
# 5-Fold Cross-Validation: ADNI 4-class (CN, EMCI, LMCI, AD)
# mamba2vision_T2 (3 views: axial, coronal, sagittalAD) + HTFV
# With class-weight effective to handle imbalanced data
# =============================================================================
#
# Views: axial, coronal, sagittal
# Tissue: gm
#
# Pipeline per fold:
#   1. Train axial (120 epochs, class-weight effective)
#   2. Train coronal (120 epochs)
#   3. Train sagittal/sagittalAD (120 epochs)
#   4. Train HTFV fusion with frozen encoders (12 epochs)
#   5. Evaluate HTFV + each view on val fold
#
# Run from: /mnt/c/Users/dangnk/Desktop/tapchi/dataset
# Env: conda activate adni
# =============================================================================

set -e

PREPROCESS_ROOT="./adni2/preprocess,./adni3/preprocess"
KFOLD_DIR="./adni23/preprocess/kfold5"
OUTPUT_BASE="../output/train/kfold5_v2"
NUM_FOLDS=5
EPOCHS=120
LR="1e-4"
WARMUP=10
BATCH=156
VAL_BATCH=112

# ─── Step 0: Create splits for ADNI2+3 ───
echo "=========================================="
echo "Step 0: Creating ADNI2+3 5-fold splits..."
echo "=========================================="

# Ensure data folders are named 'raw' for dataset loader compatibility
if [ -d "./adni2/preprocess/adni2" ] && [ ! -e "./adni2/preprocess/raw" ]; then
  mv ./adni2/preprocess/adni2 ./adni2/preprocess/raw
  echo "Renamed: ./adni2/preprocess/adni2 -> raw"
fi
if [ -d "./adni3/preprocess/adni3" ] && [ ! -e "./adni3/preprocess/raw" ]; then
  mv ./adni3/preprocess/adni3 ./adni3/preprocess/raw
  echo "Renamed: ./adni3/preprocess/adni3 -> raw"
fi
# Remove stale symlinks if they exist
[ -L "./adni2/preprocess/raw" ] && rm ./adni2/preprocess/raw && mv ./adni2/preprocess/adni2 ./adni2/preprocess/raw 2>/dev/null || true
[ -L "./adni3/preprocess/raw" ] && rm ./adni3/preprocess/raw && mv ./adni3/preprocess/adni3 ./adni3/preprocess/raw 2>/dev/null || true

mkdir -p ./adni23/preprocess
if [ ! -f "${KFOLD_DIR}/fold_0.json" ]; then
  python create_adni23_splits.py \
    --output-dir ./adni23/preprocess \
    --k $NUM_FOLDS \
    --seed 42
fi
echo "Splits ready: $KFOLD_DIR"

# ─── Loop over folds ───
START_FOLD=${START_FOLD:-0}

for FOLD in $(seq $START_FOLD $((NUM_FOLDS - 1))); do
  echo ""
  echo "=========================================="
  echo "FOLD $FOLD / $((NUM_FOLDS - 1))  [4-class, 3-view, class-weight effective]"
  echo "=========================================="

  SPLIT_JSON="${KFOLD_DIR}/fold_${FOLD}.json"
  FOLD_OUT="${OUTPUT_BASE}/fold_${FOLD}"

  # ─── Step 1: Train Axial ───
  echo "[Fold $FOLD] Training Axial (${EPOCHS} epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view axial \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 4 \
    --class 4 \
    --input-size 3 224 224 \
    --batch-size $BATCH \
    --validation-batch-size $VAL_BATCH \
    --lr $LR \
    --warmup-epochs $WARMUP \
    --epochs $EPOCHS \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --class-weight effective --ordinal-loss --smoothing 0 \
    --output ${FOLD_OUT}/axial_gm \
    --tag fold${FOLD}

  # ─── Step 2: Train Oblique Coronal Hippo ───
  echo "[Fold $FOLD] Training Oblique Coronal Hippo (${EPOCHS} epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view coronal \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 4 \
    --class 4 \
    --input-size 3 224 224 \
    --batch-size $BATCH \
    --validation-batch-size $VAL_BATCH \
    --lr $LR \
    --warmup-epochs $WARMUP \
    --epochs $EPOCHS \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --class-weight effective --ordinal-loss --smoothing 0 \
    --output ${FOLD_OUT}/coronal_gm \
    --tag fold${FOLD}

  # ─── Step 3: Train Sagittal (sagittalAD) ───
  echo "[Fold $FOLD] Training Sagittal (${EPOCHS} epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view sagittal \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 4 \
    --class 4 \
    --input-size 3 224 224 \
    --batch-size $BATCH \
    --validation-batch-size $VAL_BATCH \
    --lr $LR \
    --warmup-epochs $WARMUP \
    --epochs $EPOCHS \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --class-weight effective --ordinal-loss --smoothing 0 \
    --output ${FOLD_OUT}/sagittal_gm \
    --tag fold${FOLD}

  # ─── Find best checkpoints ───
  AXIAL_CKPT=$(find ${FOLD_OUT}/axial_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  OBLIQUE_CKPT=$(find ${FOLD_OUT}/coronal_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  SAGITTAL_CKPT=$(find ${FOLD_OUT}/sagittal_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)

  if [ -z "$AXIAL_CKPT" ]; then
    AXIAL_CKPT=$(find ${FOLD_OUT}/axial_gm/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi
  if [ -z "$OBLIQUE_CKPT" ]; then
    OBLIQUE_CKPT=$(find ${FOLD_OUT}/coronal_gm/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi
  if [ -z "$SAGITTAL_CKPT" ]; then
    SAGITTAL_CKPT=$(find ${FOLD_OUT}/sagittal_gm/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi

  echo "[Fold $FOLD] Axial ckpt: $AXIAL_CKPT"
  echo "[Fold $FOLD] Oblique Hippo ckpt: $OBLIQUE_CKPT"
  echo "[Fold $FOLD] Sagittal ckpt: $SAGITTAL_CKPT"

  # ─── Step 4: Train HTFV Fusion (3 views, frozen encoders) ───
  echo "[Fold $FOLD] Training HTFV fusion (12 epochs, frozen, 3 views)..."
  python mamba2vision/train.py \
    --triview \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names axial,coronal,sagittal \
    --model htfv_mamba2_vision_t2 \
    --num-classes 4 \
    --class 4 \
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
    --view-names axial,coronal,sagittal \
    --num-classes 4 \
    --class-names CN,EMCI,LMCI,AD \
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
    --num-classes 4 \
    --class-names CN,EMCI,LMCI,AD \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_axial

  echo "[Fold $FOLD] Evaluating Oblique Coronal Hippo..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $OBLIQUE_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names coronal \
    --num-classes 4 \
    --class-names CN,EMCI,LMCI,AD \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_coronal

  echo "[Fold $FOLD] Evaluating Sagittal..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $SAGITTAL_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names sagittal \
    --num-classes 4 \
    --class-names CN,EMCI,LMCI,AD \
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
echo "All done! 4-class 3-view (axial + hippo_coronal + sagittalAD) results in ${OUTPUT_BASE}/summary/"
