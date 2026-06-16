#!/bin/bash
# =============================================================================
# 5-Fold Cross-Validation: EMCI vs LMCI Binary Classification
# mamba2vision_T2 (3 views) + HTFV fusion
# =============================================================================
#
# Pipeline per fold:
#   1. Train axial mamba2vision_T2 (80 epochs)
#   2. Train oblique_coronal mamba2vision_T2 (80 epochs)
#   3. Train sagittal mamba2vision_T2 (80 epochs)
#   4. Train HTFV fusion with frozen encoders from step 1-3 (12 epochs)
#   5. Evaluate HTFV on val fold
#
# Run from: /mnt/c/Users/dangnk/Desktop/tapchi/dataset
# Env: conda activate adni
# =============================================================================

set -e

PREPROCESS_ROOT="./adni1/preprocess,./adni2/preprocess,./adni3/preprocess"
KFOLD_DIR="./adni123/preprocess/kfold5"
OUTPUT_BASE="../output/train/kfold5_emci_lmci"
NUM_FOLDS=5

echo "=========================================="
echo "Starting 5-fold CV for EMCI vs LMCI task"
echo "Reusing splits from: $KFOLD_DIR"
echo "Outputs base: $OUTPUT_BASE"
echo "=========================================="

# ─── Loop over folds ───
START_FOLD=${START_FOLD:-0}

for FOLD in $(seq $START_FOLD $((NUM_FOLDS - 1))); do
  echo ""
  echo "=========================================="
  echo "FOLD $FOLD / $((NUM_FOLDS - 1))"
  echo "=========================================="

  SPLIT_JSON="${KFOLD_DIR}/fold_${FOLD}.json"
  FOLD_OUT="${OUTPUT_BASE}/fold_${FOLD}"

  # ─── Step 1: Train Axial ───
  echo "[Fold $FOLD] Training Axial mamba2vision_T2 (80 epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view axial \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 2 \
    --class 2 \
    --binary-task emci_lmci \
    --input-size 3 224 224 \
    --batch-size 156 \
    --validation-batch-size 112 \
    --lr 1e-4 \
    --warmup-epochs 10 \
    --epochs 80 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --mixup 0.2 \
    --cutmix 0.2 \
    --mixup-prob 0.5 \
    --mixup-switch-prob 0.5 \
    --mixup-off-epoch 70 \
    --output ${FOLD_OUT}/axial_gm \
    --tag fold${FOLD}

  # ─── Step 2: Train Oblique Coronal ───
  echo "[Fold $FOLD] Training Oblique Coronal mamba2vision_T2 (80 epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view oblique_coronal \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 2 \
    --class 2 \
    --binary-task emci_lmci \
    --input-size 3 224 224 \
    --batch-size 156 \
    --validation-batch-size 112 \
    --lr 1e-4 \
    --warmup-epochs 10 \
    --epochs 80 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --mixup 0.2 \
    --cutmix 0.2 \
    --mixup-prob 0.5 \
    --mixup-switch-prob 0.5 \
    --mixup-off-epoch 70 \
    --output ${FOLD_OUT}/oblique_coronal_gm \
    --tag fold${FOLD}

  # ─── Step 3: Train Sagittal ───
  echo "[Fold $FOLD] Training Sagittal mamba2vision_T2 (80 epochs)..."
  python mamba2vision/train.py \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-view sagittal \
    --preprocess-tissue gm \
    --val-split val \
    --model mamba2vision_T2 \
    --num-classes 2 \
    --class 2 \
    --binary-task emci_lmci \
    --input-size 3 224 224 \
    --batch-size 156 \
    --validation-batch-size 112 \
    --lr 1e-4 \
    --warmup-epochs 10 \
    --epochs 80 \
    --amp \
    --workers 4 \
    --crop-pct 1.0 \
    --mixup 0.2 \
    --cutmix 0.2 \
    --mixup-prob 0.5 \
    --mixup-switch-prob 0.5 \
    --mixup-off-epoch 70 \
    --output ${FOLD_OUT}/sagittal_gm \
    --tag fold${FOLD}

  # ─── Find best checkpoints from steps 1-3 ───
  AXIAL_CKPT=$(find ${FOLD_OUT}/axial_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  OBLIQUE_CKPT=$(find ${FOLD_OUT}/oblique_coronal_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  SAGITTAL_CKPT=$(find ${FOLD_OUT}/sagittal_gm/ -name "model_best.pth.tar" 2>/dev/null | head -1)

  # Fallback: latest checkpoint if model_best not found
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
    --num-classes 2 \
    --class 2 \
    --binary-task emci_lmci \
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

  # ─── Step 5: Evaluate HTFV on val fold ───
  HTFV_CKPT=$(find ${FOLD_OUT}/htfv_gm_frozen/ -name "model_best.pth.tar" 2>/dev/null | head -1)
  if [ -z "$HTFV_CKPT" ]; then
    HTFV_CKPT=$(find ${FOLD_OUT}/htfv_gm_frozen/ -name "checkpoint-*.pth.tar" 2>/dev/null | sort | tail -1)
  fi
  echo "[Fold $FOLD] HTFV ckpt: $HTFV_CKPT"

  echo "[Fold $FOLD] Evaluating HTFV on val set..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $HTFV_CKPT \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names axial,oblique_coronal,sagittal \
    --num-classes 2 \
    --class-names EMCI,LMCI \
    --batch-size 4 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_htfv

  # ─── Step 6: Evaluate each single-view branch on val fold ───
  echo "[Fold $FOLD] Evaluating Axial on val set..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $AXIAL_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names axial \
    --num-classes 2 \
    --class-names EMCI,LMCI \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_axial

  echo "[Fold $FOLD] Evaluating Oblique Coronal on val set..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $OBLIQUE_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names oblique_coronal \
    --num-classes 2 \
    --class-names EMCI,LMCI \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_oblique_coronal

  echo "[Fold $FOLD] Evaluating Sagittal on val set..."
  python mamba2vision/evaluate_test.py \
    --checkpoint $SAGITTAL_CKPT \
    --model mamba2vision_T2 \
    --preprocess-root $PREPROCESS_ROOT \
    --scan-splits-json $SPLIT_JSON \
    --preprocess-tissue gm \
    --view-names sagittal \
    --num-classes 2 \
    --class-names EMCI,LMCI \
    --batch-size 32 \
    --workers 4 \
    --output-dir ${FOLD_OUT}/test_sagittal

  echo "[Fold $FOLD] Done!"
done

# ─── Step 6: Aggregate results across folds ───
echo ""
echo "=========================================="
echo "Aggregating K-Fold results..."
echo "=========================================="
python aggregate_kfold_results.py \
  --results-dir $OUTPUT_BASE \
  --k $NUM_FOLDS \
  --output-dir ${OUTPUT_BASE}/summary

echo ""
echo "All done! Results in ${OUTPUT_BASE}/summary/"
