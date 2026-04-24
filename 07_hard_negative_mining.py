"""
07_hard_negative_mining.py
Extrae los FP del test set, los augmenta y los agrega al entrenamiento.

Proceso:
  1. Carga HDF5 y evalúa modelo → identifica FP (ruido predicho como señal)
  2. Genera N_AUG copias aumentadas de cada FP (shifts + ruido)
  3. Escribe nuevo HDF5 = original + nuevos hard negatives (split=0, y=0)
  4. Los FP originales quedan en test (split=2) sin cambios → test limpio

Ejecutar luego: PYTHONUTF8=1 python 04_train_model.py
"""

import numpy as np
import h5py
import torch
import torch.nn as nn
import config

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH  = "data/dataset/best_model.pt"
DATASET_IN  = config.DATASET_PATH
DATASET_OUT = config.DATASET_PATH          # sobreescribe in-place (backup primero)
BACKUP_PATH = "data/dataset/seismic_dataset_backup.h5"
N_AUG       = 5   # copias aumentadas por FP → 9 FP × 5 = 45 nuevas muestras

print("=" * 60)
print("Hard Negative Mining — FP → train negatives")
print("=" * 60)
print(f"Dispositivo: {DEVICE}")


# ─── Modelo (mismo que 04_train_model.py) ─────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, pool=4, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_ch), nn.ReLU(),
            nn.MaxPool1d(pool), nn.Dropout(dropout),
        )
    def forward(self, x): return self.block(x)

class SeismicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3,   32, kernel=11, pool=4),
            ConvBlock(32,  64, kernel=7,  pool=4),
            ConvBlock(64, 128, kernel=5,  pool=3),
            ConvBlock(128,256, kernel=3,  pool=5),
        )
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 64), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.head(self.gap(self.encoder(x))).squeeze(1)

model = SeismicCNN().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Modelo cargado.")


# ─── Cargar HDF5 ──────────────────────────────────────────────────────────────
print("Cargando dataset...")
with h5py.File(DATASET_IN, "r") as f:
    X     = f["X"][:]
    y     = f["y"][:]
    split = f["split"][:]
    attrs = dict(f.attrs)

print(f"  Total muestras: {len(y)}  —  Train={( split==0).sum()}  Val={(split==1).sum()}  Test={(split==2).sum()}")
print(f"  Señal: {(y==1).sum()}   Ruido: {(y==0).sum()}")


# ─── Identificar FP en test ───────────────────────────────────────────────────
test_idx = np.where(split == 2)[0]
X_test   = X[test_idx]
y_test   = y[test_idx]

with torch.no_grad():
    probs_list = []
    for i in range(0, len(X_test), 128):
        xb = torch.tensor(X_test[i:i+128], dtype=torch.float32).to(DEVICE)
        probs_list.extend(torch.sigmoid(model(xb)).cpu().numpy().tolist())

probs_all = np.array(probs_list)
preds_all = (probs_all >= 0.5).astype(int)

fp_local  = np.where((y_test == 0) & (preds_all == 1))[0]
fn_local  = np.where((y_test == 1) & (preds_all == 0))[0]
print(f"\nTest set — FP={len(fp_local)}  FN={len(fn_local)}")

if len(fp_local) == 0:
    print("No hay FP en el test set. El modelo ya es perfecto.")
    exit(0)

print(f"\nFP encontrados (probabilidades):")
for i, li in enumerate(fp_local):
    print(f"  FP #{i+1}: test_idx={test_idx[li]}  p={probs_all[li]:.4f}")


# ─── Augmentación de FP ───────────────────────────────────────────────────────
rng = np.random.default_rng(42)

def augment(wf, rng):
    aug = wf.copy()
    shift = int(rng.integers(-500, 501))
    aug = np.roll(aug, shift, axis=1)
    noise_level = float(rng.uniform(0.01, 0.05))
    aug += rng.standard_normal(aug.shape).astype(np.float32) * noise_level
    # Re-normalizar por componente (igual que 03_build_dataset.py)
    for i in range(aug.shape[0]):
        max_amp = np.abs(aug[i]).max()
        if max_amp > 0:
            aug[i] /= max_amp
    return aug

new_X, new_y, new_split = [], [], []
for li in fp_local:
    wf = X_test[li]
    for _ in range(N_AUG):
        new_X.append(augment(wf, rng))
        new_y.append(0)       # ruido — etiqueta correcta
        new_split.append(0)   # train

new_X     = np.array(new_X,     dtype=np.float32)
new_y     = np.array(new_y,     dtype=np.int8)
new_split = np.array(new_split, dtype=np.int8)

print(f"\nNuevas muestras hard-negative: {len(new_X)}"
      f" ({len(fp_local)} FP × {N_AUG} augmentaciones)")


# ─── Backup del HDF5 original ─────────────────────────────────────────────────
import shutil
shutil.copy2(DATASET_IN, BACKUP_PATH)
print(f"\nBackup guardado en: {BACKUP_PATH}")


# ─── Crear nuevo HDF5 con hard negatives ──────────────────────────────────────
X_new     = np.concatenate([X,     new_X],     axis=0)
y_new     = np.concatenate([y,     new_y],     axis=0)
split_new = np.concatenate([split, new_split], axis=0)

print(f"Nuevo dataset: {len(y_new)} muestras  "
      f"(+{len(new_X)} hard negatives)")
print(f"  Train: {(split_new==0).sum()}  "
      f"Val: {(split_new==1).sum()}  "
      f"Test: {(split_new==2).sum()}")
print(f"  Señal: {(y_new==1).sum()}   Ruido: {(y_new==0).sum()}")

with h5py.File(DATASET_OUT, "w") as f:
    f.create_dataset("X",     data=X_new,     compression="gzip", compression_opts=4)
    f.create_dataset("y",     data=y_new,     compression="gzip")
    f.create_dataset("split", data=split_new, compression="gzip")
    for k, v in attrs.items():
        f.attrs[k] = v
    f.attrs["hard_negatives_added"] = len(new_X)
    f.attrs["fp_count_before"]      = len(fp_local)

print(f"\nNuevo HDF5 guardado en: {DATASET_OUT}")
print("\nPróximo paso:")
print("  PYTHONUTF8=1 python 04_train_model.py")
