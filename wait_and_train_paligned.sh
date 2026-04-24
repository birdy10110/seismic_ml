#!/usr/bin/env bash
# Espera a que seismic_dataset_paligned.h5 exista y lanza entrenamiento CNN
HDF5="data/dataset/seismic_dataset_paligned.h5"
LOG="data/dataset/train_paligned.log"

echo "$(date '+%H:%M:%S') — Esperando $HDF5 ..."
while [ ! -f "$HDF5" ]; do
    sleep 30
done

echo "$(date '+%H:%M:%S') — HDF5 listo. Lanzando entrenamiento CNN P-alineado..."
PYTHONUTF8=1 .venv311/Scripts/python 04_train_model.py \
    --dataset "$HDF5" \
    --model-out data/dataset/best_model_paligned.pt \
    > "$LOG" 2>&1
echo "$(date '+%H:%M:%S') — Entrenamiento terminado. Log: $LOG"
