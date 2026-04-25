#!/usr/bin/env bash
# Waits for the volcanic-filter dataset build to finish and launches training
BUILD_LOG="data/dataset/build_volcanic_filter.log"
TRAIN_LOG="data/dataset/train_volcanic_filter.log"
HDF5="data/dataset/seismic_dataset.h5"

echo "$(date '+%H:%M:%S') — Waiting for build to finish..."
until grep -q "Dataset saved to" "$BUILD_LOG" 2>/dev/null; do
    sleep 30
done

echo "$(date '+%H:%M:%S') — Build complete. Launching CNN training..."
PYTHONUTF8=1 .venv311/Scripts/python 04_train_model.py \
    --dataset "$HDF5" \
    --model-out data/dataset/best_model_volcanic_filter.pt \
    > "$TRAIN_LOG" 2>&1
echo "$(date '+%H:%M:%S') — Training complete. Log: $TRAIN_LOG"
