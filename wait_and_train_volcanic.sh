#!/usr/bin/env bash
# Espera a que rebuild con filtro volcánico termine y lanza entrenamiento
BUILD_LOG="data/dataset/build_volcanic_filter.log"
TRAIN_LOG="data/dataset/train_volcanic_filter.log"
HDF5="data/dataset/seismic_dataset.h5"

echo "$(date '+%H:%M:%S') — Esperando que build termine..."
until grep -q "Dataset guardado en" "$BUILD_LOG" 2>/dev/null; do
    sleep 30
done

echo "$(date '+%H:%M:%S') — Build completo. Lanzando entrenamiento CNN..."
PYTHONUTF8=1 .venv311/Scripts/python 04_train_model.py \
    --dataset "$HDF5" \
    --model-out data/dataset/best_model_volcanic_filter.pt \
    > "$TRAIN_LOG" 2>&1
echo "$(date '+%H:%M:%S') — Entrenamiento terminado. Log: $TRAIN_LOG"
