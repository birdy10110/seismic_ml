"""
04_train_model.py
CNN 1D para clasificación: señal sísmica (1) vs ruido ambiental (0).

Arquitectura: bloques Conv1D → BatchNorm → ReLU → MaxPool → Dropout
              Global Average Pooling → FC → Sigmoid

Entrada : (batch, 3, 6000)   — 3 componentes, 60 s a 100 Hz
Salida  : (batch, 1)         — probabilidad de ser señal sísmica
"""

import os
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")   # sin display (funciona en cualquier entorno)
import matplotlib.pyplot as plt
import argparse
import config

_p = argparse.ArgumentParser(add_help=False)
_p.add_argument("--dataset",   default=config.DATASET_PATH)
_p.add_argument("--model-out", default="data/dataset/best_model.pt")
_args, _ = _p.parse_known_args()
DATASET_PATH = _args.dataset
MODEL_OUT    = _args.model_out
_stem        = os.path.splitext(os.path.basename(MODEL_OUT))[0]

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32        # MX330 tiene 2 GB VRAM → máximo 32
EPOCHS     = 60
LR         = 1e-3
SEED       = 42
EARLY_STOP_PATIENCE = 10   # detener si val_loss no mejora en N épocas

torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Usando dispositivo: {DEVICE}")


# ─── Dataset ──────────────────────────────────────────────────────────────────

class SeismicDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─── Modelo ───────────────────────────────────────────────────────────────────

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
    """
    CNN 1D ligera — funciona bien en CPU.
    Receptive field final ≈ 400 muestras (4 s a 100 Hz).
    """
    def __init__(self, n_channels=3, n_samples=6000):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(n_channels,  32, kernel=11, pool=4),   # → 1500
            ConvBlock(32,          64, kernel=7,  pool=4),   # →  375
            ConvBlock(64,         128, kernel=5,  pool=3),   # →  125
            ConvBlock(128,        256, kernel=3,  pool=5),   # →   25
        )
        self.gap = nn.AdaptiveAvgPool1d(1)   # → (batch, 256, 1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.gap(self.encoder(x))).squeeze(1)


# ─── Cargar datos ─────────────────────────────────────────────────────────────

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"No se encontró el dataset en {DATASET_PATH}.\n"
        "Ejecuta primero: python 03_build_dataset.py"
    )

print("Cargando dataset...")
with h5py.File(DATASET_PATH, "r") as f:
    X     = f["X"][:]
    y     = f["y"][:]
    split = f["split"][:]   # 0=train | 1=val | 2=test (asignado por evento en 03)

print(f"  Shape X : {X.shape}")
print(f"  Señal   : {(y == 1).sum()}    Ruido: {(y == 0).sum()}")

dataset = SeismicDataset(X, y)

# Usar el split guardado en el HDF5 (por evento, sin data leakage de augmentation)
train_idx = np.where(split == 0)[0]
val_idx   = np.where(split == 1)[0]
test_idx  = np.where(split == 2)[0]

train_ds = Subset(dataset, train_idx)
val_ds   = Subset(dataset, val_idx)
test_ds  = Subset(dataset, test_idx)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"\nTrain: {len(train_idx)}  Val: {len(val_idx)}  Test: {len(test_idx)}")

# ─── Entrenamiento ────────────────────────────────────────────────────────────

model     = SeismicCNN(n_channels=3, n_samples=X.shape[2]).to(DEVICE)
pos_w     = torch.tensor([2.0]).to(DEVICE)   # penaliza FN el doble → sube recall de señal
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=4
)

history = {"train_loss": [], "val_loss": [], "val_acc": []}

print(f"\nEntrenando {EPOCHS} épocas en {DEVICE}...\n")
best_val_loss   = float("inf")
epochs_sin_mejora = 0   # contador para early stopping

for epoch in range(1, EPOCHS + 1):
    # ── Train
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(yb)
    train_loss /= len(train_ds)

    # ── Val
    model.eval()
    val_loss = 0.0
    correct  = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            val_loss += criterion(logits, yb).item() * len(yb)
            preds    = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == yb).sum().item()

    val_loss /= len(val_ds)
    val_acc   = correct / len(val_ds)

    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    # Guardar mejor modelo (early stopping)
    if val_loss < best_val_loss:
        best_val_loss     = val_loss
        epochs_sin_mejora = 0
        torch.save(model.state_dict(), MODEL_OUT)
        flag = " ← mejor"
    else:
        epochs_sin_mejora += 1
        flag = ""

    # Checkpoint cada 10 épocas
    if epoch % 10 == 0:
        torch.save(model.state_dict(), f"data/dataset/{_stem}_ep{epoch:03d}.pt")

    print(f"Época {epoch:3d}/{EPOCHS}  "
          f"train_loss={train_loss:.4f}  "
          f"val_loss={val_loss:.4f}  "
          f"val_acc={val_acc:.3f}{flag}")

    if epochs_sin_mejora >= EARLY_STOP_PATIENCE:
        print(f"\nEarly stopping: val_loss no mejoró en {EARLY_STOP_PATIENCE} épocas.")
        break

# ─── Evaluación en test ───────────────────────────────────────────────────────

print("\nCargando mejor modelo para evaluación en test...")
model.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE, weights_only=True))
model.eval()

all_preds, all_probs, all_labels = [], [], []
with torch.no_grad():
    for xb, yb in test_loader:
        logits = model(xb.to(DEVICE))
        probs  = torch.sigmoid(logits).cpu().numpy()
        preds  = (probs >= 0.5).astype(int)
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(yb.numpy().astype(int).tolist())

print("\n" + "=" * 60)
print("Classification report (test set)")
print("=" * 60)
print(classification_report(all_labels, all_preds,
                             target_names=["noise", "seismic signal"]))

cm = confusion_matrix(all_labels, all_preds)
print("Confusion matrix:")
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

auc = roc_auc_score(all_labels, all_probs)
fpr, tpr, _ = roc_curve(all_labels, all_probs)
print(f"\nAUC-ROC: {auc:.4f}")

# ─── Training curves ──────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
epochs_range = range(1, len(history["train_loss"]) + 1)

axes[0].plot(epochs_range, history["train_loss"], label="Train")
axes[0].plot(epochs_range, history["val_loss"],   label="Val")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(epochs_range, history["val_acc"])
axes[1].set_title("Accuracy (Val)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylim(0, 1)

# ROC curve on test set (event-level split, no leakage)
axes[2].plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
axes[2].plot([0, 1], [0, 1], "k--", lw=1)
axes[2].set_title("ROC Curve (test set)")
axes[2].set_xlabel("False Positive Rate")
axes[2].set_ylabel("True Positive Rate")
axes[2].set_xlim(0, 1)
axes[2].set_ylim(0, 1)
axes[2].legend(loc="lower right")

plt.tight_layout()
plot_path = f"data/dataset/training_curves_{_stem}.png"
plt.savefig(plot_path, dpi=120)
print(f"\nCurvas guardadas en: {plot_path}")
print(f"Modelo guardado en : {MODEL_OUT}")
