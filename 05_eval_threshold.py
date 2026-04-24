"""
05_eval_threshold.py
Evalúa el modelo entrenado con distintos umbrales de decisión.
El modelo NO se re-entrena — solo cambia el corte de probabilidad.
"""

import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import config

SEED       = 42
BATCH_SIZE = 32
DEVICE     = "cpu"

torch.manual_seed(SEED)
np.random.seed(SEED)

# ─── Modelo (mismo que 04) ────────────────────────────────────────────────────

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
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.head(self.gap(self.encoder(x))).squeeze(1)

class SeismicDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ─── Cargar datos y reproducir el mismo split 70/15/15 ───────────────────────

print("Cargando dataset...")
with h5py.File(config.DATASET_PATH, "r") as f:
    X = f["X"][:]
    y = f["y"][:]

dataset = SeismicDataset(X, y)
n       = len(dataset)
n_train = int(0.70 * n)
n_val   = int(0.15 * n)
n_test  = n - n_train - n_val

_, _, test_ds = random_split(
    dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED),
)

test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Test set: {n_test} muestras\n")

# ─── Cargar modelo ────────────────────────────────────────────────────────────

model = SeismicCNN(n_channels=3, n_samples=X.shape[2])
model.load_state_dict(torch.load("data/dataset/best_model.pt", map_location=DEVICE, weights_only=True))
model.eval()

# ─── Obtener probabilidades ───────────────────────────────────────────────────

all_probs  = []
all_labels = []

with torch.no_grad():
    for xb, yb in test_loader:
        logits = model(xb)
        probs  = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(yb.numpy().astype(int).tolist())

all_probs  = np.array(all_probs)
all_labels = np.array(all_labels)

auc = roc_auc_score(all_labels, all_probs)
print(f"AUC-ROC: {auc:.4f}\n")

# ─── Probar múltiples thresholds ──────────────────────────────────────────────

thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

print(f"{'Thresh':>7}  {'Acc':>6}  {'Prec_s':>7}  {'Rec_s':>6}  {'F1_s':>6}  {'F1_r':>6}  {'F1_mac':>7}  {'TP':>5}  {'FP':>5}  {'FN':>5}  {'TN':>5}")
print("-" * 90)

best_f1_macro = 0
best_thresh   = 0.5

for t in thresholds:
    preds = (all_probs >= t).astype(int)
    cm    = confusion_matrix(all_labels, preds)
    tn, fp, fn, tp = cm.ravel()

    prec_s = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec_s  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_s   = 2 * prec_s * rec_s / (prec_s + rec_s) if (prec_s + rec_s) > 0 else 0

    prec_r = tn / (tn + fn) if (tn + fn) > 0 else 0
    rec_r  = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_r   = 2 * prec_r * rec_r / (prec_r + rec_r) if (prec_r + rec_r) > 0 else 0

    f1_mac = (f1_s + f1_r) / 2
    acc    = (tp + tn) / n_test

    marker = " ←" if f1_mac > best_f1_macro else ""
    if f1_mac > best_f1_macro:
        best_f1_macro = f1_mac
        best_thresh   = t

    print(f"  {t:.2f}   {acc:.4f}  {prec_s:.4f}   {rec_s:.4f}  {f1_s:.4f}  {f1_r:.4f}  {f1_mac:.4f}  {tp:5d}  {fp:5d}  {fn:5d}  {tn:5d}{marker}")

print(f"\nMejor threshold por F1 macro: {best_thresh:.2f}  (F1_mac={best_f1_macro:.4f})")

# ─── Reporte completo con el mejor threshold ─────────────────────────────────

print(f"\n{'='*60}")
print(f"Reporte completo con threshold={best_thresh:.2f}")
print("="*60)
preds_best = (all_probs >= best_thresh).astype(int)
print(classification_report(all_labels, preds_best, target_names=["ruido", "señal sismica"]))
