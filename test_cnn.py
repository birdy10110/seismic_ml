"""
test_cnn.py
Prueba rápida del modelo CNN entrenado sobre el conjunto de test.

Muestra:
  - Matriz de confusión
  - Reporte de clasificación (precision, recall, F1)
  - Distribución de probabilidades predichas
  - 3 ejemplos de señal correctamente clasificada
  - 3 ejemplos de ruido correctamente clasificado
  - Todos los errores (FP y FN) si los hay

Uso:
    PYTHONUTF8=1 python test_cnn.py
"""

import os
import sys
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
MODEL_PATH = "data/dataset/best_model.pt"
OUT_PATH   = "data/dataset/test_results.png"


# ─── Arquitectura (idéntica a 04_train_model.py) ─────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, stride=1, pool=4, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      stride=stride, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.MaxPool1d(pool),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class SeismicCNN(nn.Module):
    def __init__(self, n_channels=3, n_samples=6000):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(n_channels,  32, kernel=11, pool=4),
            ConvBlock(32,          64, kernel=7,  pool=4),
            ConvBlock(64,         128, kernel=5,  pool=3),
            ConvBlock(128,        256, kernel=3,  pool=5),
        )
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.gap(self.encoder(x))).squeeze(1)


# ─── Dataset ──────────────────────────────────────────────────────────────────

class SeismicDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─── Carga ────────────────────────────────────────────────────────────────────

print(f"Dispositivo: {DEVICE}")

if not os.path.exists(config.DATASET_PATH):
    print(f"ERROR: No se encontró {config.DATASET_PATH}")
    print("Ejecuta primero: python 03_build_dataset.py")
    sys.exit(1)

if not os.path.exists(MODEL_PATH):
    print(f"ERROR: No se encontró {MODEL_PATH}")
    print("Ejecuta primero: python 04_train_model.py")
    sys.exit(1)

print("Cargando dataset...")
with h5py.File(config.DATASET_PATH, "r") as f:
    X     = f["X"][:]
    y     = f["y"][:]
    split = f["split"][:]

test_idx = np.where(split == 2)[0]
print(f"  Total muestras : {len(X)}")
print(f"  Muestras test  : {len(test_idx)}  "
      f"(señal={int((y[test_idx]==1).sum())}  ruido={int((y[test_idx]==0).sum())})")

dataset  = SeismicDataset(X, y)
test_ds  = Subset(dataset, test_idx)
test_dl  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

print("Cargando modelo...")
model = SeismicCNN().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()


# ─── Inferencia ───────────────────────────────────────────────────────────────

all_probs  = []
all_labels = []

with torch.no_grad():
    for xb, yb in test_dl:
        xb = xb.to(DEVICE)
        logits = model(xb)
        probs  = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(yb.numpy().tolist())

probs  = np.array(all_probs)
labels = np.array(all_labels, dtype=int)
preds  = (probs >= 0.5).astype(int)


# ─── Métricas ─────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("RESULTADOS EN TEST")
print("=" * 55)

cm = confusion_matrix(labels, preds)
tn, fp, fn, tp = cm.ravel()
print(f"\nMatriz de confusión:")
print(f"          Pred Ruido  Pred Señal")
print(f"Real Ruido    {tn:5d}      {fp:5d}   ← Falsos Positivos (FP)")
print(f"Real Señal    {fn:5d}      {tp:5d}   ← Verdaderos Positivos (TP)")

print(f"\nVerdaderos Negativos (TN) : {tn:5d}  ruido bien clasificado")
print(f"Verdaderos Positivos (TP) : {tp:5d}  señal bien clasificada")
print(f"Falsos Positivos    (FP)  : {fp:5d}  ruido confundido con señal")
print(f"Falsos Negativos    (FN)  : {fn:5d}  señal perdida — más crítico")

accuracy = (tn + tp) / len(labels)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"\nAccuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f}  (de las señales detectadas, cuántas son reales)")
print(f"Recall    : {recall:.4f}  (de todas las señales reales, cuántas detectó)")
print(f"F1-score  : {f1:.4f}")

print("\nReporte completo:")
print(classification_report(labels, preds,
                             target_names=["Ruido", "Señal sísmica"],
                             digits=4))

# Índices en el array original de test
test_labels_arr = y[test_idx]
test_X_arr      = X[test_idx]


# ─── Figuras ──────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 14))
fig.suptitle(f"Seismic CNN — Test Set ({len(test_idx)} samples)\n"
             f"Accuracy={accuracy*100:.2f}%  F1={f1:.4f}  "
             f"TP={tp}  TN={tn}  FP={fp}  FN={fn}",
             fontsize=13, fontweight="bold")

# 1. Predicted probability distribution
ax1 = fig.add_subplot(3, 3, 1)
ax1.hist(probs[labels == 0], bins=50, alpha=0.6, color="steelblue", label="True Noise")
ax1.hist(probs[labels == 1], bins=50, alpha=0.6, color="tomato",    label="True Signal")
ax1.axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Threshold 0.5")
ax1.set_xlabel("Predicted probability (seismic signal)")
ax1.set_ylabel("Number of samples")
ax1.set_title("Predicted Probability Distribution")
ax1.legend(fontsize=8)

# 2. Confusion matrix
ax2 = fig.add_subplot(3, 3, 2)
im = ax2.imshow(cm, cmap="Blues")
ax2.set_xticks([0, 1]); ax2.set_yticks([0, 1])
ax2.set_xticklabels(["Pred Noise", "Pred Signal"])
ax2.set_yticklabels(["True Noise", "True Signal"])
for i in range(2):
    for j in range(2):
        ax2.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
ax2.set_title("Confusion Matrix")
plt.colorbar(im, ax=ax2)

# 3–5. True Positive examples
tp_idx = np.where((labels == 1) & (preds == 1))[0]
for k, idx in enumerate(tp_idx[:3]):
    ax = fig.add_subplot(3, 3, 3 + k)
    wave = test_X_arr[idx]   # (3, 6000)
    t    = np.arange(6000) / 100.0
    for ch, (color, name) in enumerate(zip(["k", "b", "r"], ["Z", "N", "E"])):
        ax.plot(t, wave[ch] + ch * 15, color=color, linewidth=0.5, label=name)
    ax.set_title(f"TP — Correct Signal  (p={probs[idx]:.3f})", fontsize=9)
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(0, 60)

# 6–8. Errors (FP/FN) or True Negatives if no errors
error_fp = np.where((labels == 0) & (preds == 1))[0]
error_fn = np.where((labels == 1) & (preds == 0))[0]
show_errors = list(error_fp[:2]) + list(error_fn[:1])

if len(show_errors) >= 3:
    examples = show_errors[:3]
    subplot_titles = (
        [f"FP — Noise as Signal (p={probs[i]:.3f})" for i in error_fp[:2]] +
        [f"FN — Missed Signal   (p={probs[i]:.3f})" for i in error_fn[:1]]
    )
elif len(show_errors) > 0:
    examples = show_errors
    subplot_titles = [
        (f"FP p={probs[i]:.3f}" if labels[i] == 0 else f"FN p={probs[i]:.3f}")
        for i in show_errors
    ]
else:
    # No errors — show correctly classified noise
    tn_idx = np.where((labels == 0) & (preds == 0))[0]
    examples = list(tn_idx[:3])
    subplot_titles = [f"TN — Correct Noise (p={probs[i]:.3f})" for i in examples]

for k, (idx, title) in enumerate(zip(examples, subplot_titles)):
    ax = fig.add_subplot(3, 3, 6 + k)
    wave = test_X_arr[idx]
    t    = np.arange(6000) / 100.0
    for ch, (color, name) in enumerate(zip(["k", "b", "r"], ["Z", "N", "E"])):
        ax.plot(t, wave[ch] + ch * 15, color=color, linewidth=0.5, label=name)
    ax.set_title(title, fontsize=9,
                 color="red" if ("FP" in title or "FN" in title) else "black")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(0, 60)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"\nFigura guardada en: {OUT_PATH}")


# ─── Resumen de errores ───────────────────────────────────────────────────────

if fp + fn == 0:
    print("\nPerfect model on test set — zero errors.")
else:
    print(f"\nTotal errors: {fp + fn}")
    if fp > 0:
        print(f"  FP (noise classified as signal): {fp}")
        fp_probs = probs[error_fp]
        print(f"    Probabilities: min={fp_probs.min():.3f}  "
              f"max={fp_probs.max():.3f}  mean={fp_probs.mean():.3f}")
    if fn > 0:
        print(f"  FN (missed seismic signal): {fn}")
        fn_probs = probs[error_fn]
        print(f"    Probabilities: min={fn_probs.min():.3f}  "
              f"max={fn_probs.max():.3f}  mean={fn_probs.mean():.3f}")
        print("  → Missed signals are the most critical error in seismic detection")

print("\nDone.")
