"""
spectrogram_cnn.py
2D CNN for seismic classification using STFT spectrograms as input.

Difference vs 04_train_model.py (1D CNN on raw waveform):
  - Input: log-magnitude spectrogram of the 60s waveform
    (3 components × 26 frequency bins × 185 time frames)
  - Model: Conv2d instead of Conv1d → detects time-frequency patterns
  - Advantage: the model "sees" energy per band, just like a seismologist
    looking at a spectrogram to identify P and S arrivals

CRED motivation:
  The paper shows spectrograms aligned with model predictions.
  With raw waveforms, the model learns amplitude patterns; with
  spectrograms it learns spectral distribution → more robust to noise
  with high amplitude but different spectrum than seismic signals.

STFT parameters:
  n_fft = 128   → frequency resolution ≈ 0.78 Hz
  hop   = 32    → time resolution     ≈ 0.32 s
  freq  → 0–20 Hz (26 bins)
  time  → 185 frames (60 s × 100 Hz / hop)
  input shape: (batch, 3, 26, 185)

Output: data/dataset/best_spectrogram_model.pt

Usage:
  PYTHONUTF8=1 python spectrogram_cnn.py
"""

import os
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

# ─── Parameters ───────────────────────────────────────────────────────────────
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS     = 60
LR         = 1e-3
SEED       = 42
EARLY_STOP_PATIENCE = 10

MODEL_OUT  = "data/dataset/best_spectrogram_model.pt"
CURVES_OUT = "data/dataset/spectrogram_training_curves.png"
TEST_OUT   = "data/dataset/spectrogram_test_results.png"

# ─── STFT parameters ──────────────────────────────────────────────────────────
SR         = int(config.TARGET_SAMPLING_RATE)   # 100 Hz
N_FFT      = 128
HOP        = 32
FREQ_MAX   = config.FREQMAX                      # 20 Hz
# Maximum frequency bin index: freq_bin = freq * N_FFT / SR
FREQ_MAX_BIN = int(FREQ_MAX * N_FFT / SR) + 1   # = 26 bins (0–20 Hz)

torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Using device: {DEVICE}")
print(f"STFT parameters: n_fft={N_FFT}  hop={HOP}  freq_bins={FREQ_MAX_BIN}  SR={SR}")


# ─── Dataset ──────────────────────────────────────────────────────────────────
class SpectrogramDataset(Dataset):
    """
    Loads waveforms from HDF5 and computes STFT spectrograms on-the-fly.

    Per-sample pipeline:
      1. Load waveform (3, 6000) from HDF5
      2. STFT per component → (3, freq_bins, time_frames)
      3. Log-magnitude: log(|S|^2 + eps)
      4. Z-score normalization per component
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        # Hann window to reduce spectral leakage
        self.window = torch.hann_window(N_FFT)

    def __len__(self):
        return len(self.y)

    def _to_spectrogram(self, wf: np.ndarray) -> torch.Tensor:
        """wf: (3, 6000) → spec: (3, FREQ_MAX_BIN, n_frames)"""
        specs = []
        for i in range(wf.shape[0]):
            t = torch.tensor(wf[i], dtype=torch.float32)
            # torch.stft returns (freq_bins, n_frames, 2) — real and imaginary
            stft = torch.stft(
                t,
                n_fft        = N_FFT,
                hop_length   = HOP,
                win_length   = N_FFT,
                window       = self.window,
                return_complex = True,
            )
            # Power spectrogram → log-magnitude
            power = stft.abs() ** 2
            log_s = torch.log(power + 1e-9)
            # Clip to FREQ_MAX_BIN and transpose → (freq, time)
            log_s = log_s[:FREQ_MAX_BIN, :]
            # Z-score normalization per component (stabilizes training)
            mu  = log_s.mean()
            std = log_s.std() + 1e-8
            specs.append((log_s - mu) / std)
        return torch.stack(specs)   # (3, FREQ_MAX_BIN, n_frames)

    def __getitem__(self, idx):
        spec = self._to_spectrogram(self.X[idx])
        return spec, self.y[idx]


# ─── Model ────────────────────────────────────────────────────────────────────
class ConvBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=(3, 5), pool=(2, 2), dropout=0.3):
        super().__init__()
        pad = (kernel[0] // 2, kernel[1] // 2)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.MaxPool2d(pool),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.block(x)


class SpectrogramCNN(nn.Module):
    """
    2D CNN on log-magnitude spectrogram.
    Input:  (batch, 3, 26, 185)   — components × freq × time
    Output: (batch,)               — signal probability logit
    """
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock2d(3,   32, kernel=(3, 7), pool=(2, 2)),   # → (32, 13, 92)
            ConvBlock2d(32,  64, kernel=(3, 5), pool=(2, 2)),   # → (64,  6, 46)
            ConvBlock2d(64, 128, kernel=(3, 3), pool=(2, 2)),   # → (128, 3, 23)
            ConvBlock2d(128, 256, kernel=(3, 3), pool=(3, 23)), # → (256, 1,  1)
        )
        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.gap(self.encoder(x))).squeeze(1)


# ─── Load data ────────────────────────────────────────────────────────────────
if not os.path.exists(config.DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found at {config.DATASET_PATH}")

print("\nLoading dataset...")
with h5py.File(config.DATASET_PATH, "r") as f:
    X     = f["X"][:]
    y     = f["y"][:]
    split = f["split"][:]

print(f"  Shape X : {X.shape}  →  spectrogram: (3, {FREQ_MAX_BIN}, ~185)")
print(f"  Signal  : {(y==1).sum()}    Noise: {(y==0).sum()}")

# Verify dimensions of a test spectrogram
_ds_check = SpectrogramDataset(X[:1], y[:1])
_spec_ex, _ = _ds_check[0]
print(f"  Spectrogram shape: {tuple(_spec_ex.shape)}")

dataset = SpectrogramDataset(X, y)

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

# ─── Training ─────────────────────────────────────────────────────────────────
model     = SpectrogramCNN().to(DEVICE)
n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model parameters: {n_params:,}")

pos_w     = torch.tensor([2.0]).to(DEVICE)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=4
)

history = {"train_loss": [], "val_loss": [], "val_acc": []}
best_val_loss    = float("inf")
epochs_no_improve = 0

os.makedirs("data/dataset", exist_ok=True)
print(f"\nTraining for {EPOCHS} epochs with STFT spectrograms...\n")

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

    if val_loss < best_val_loss:
        best_val_loss    = val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), MODEL_OUT)
        flag = " ← best"
    else:
        epochs_no_improve += 1
        flag = ""

    if epoch % 10 == 0:
        torch.save(model.state_dict(), f"data/dataset/spectrogram_ep{epoch:03d}.pt")

    print(f"Epoch {epoch:3d}/{EPOCHS}  "
          f"train_loss={train_loss:.4f}  "
          f"val_loss={val_loss:.4f}  "
          f"val_acc={val_acc:.4f}{flag}")

    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"\nEarly stopping at epoch {epoch}.")
        break

# ─── Test evaluation ──────────────────────────────────────────────────────────
print("\nLoading best model for evaluation...")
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
print("RESULTS — Spectrogram CNN (test set)")
print("=" * 60)
print(classification_report(all_labels, all_preds,
                             target_names=["Noise", "Seismic signal"]))

cm  = confusion_matrix(all_labels, all_preds)
auc = roc_auc_score(all_labels, all_probs)
fpr, tpr, _ = roc_curve(all_labels, all_probs)
print(f"TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")
print(f"AUC-ROC: {auc:.4f}")

# ─── Training curves ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Spectrogram CNN — Training", fontsize=13)

ep_range = range(1, len(history["train_loss"]) + 1)
axes[0].plot(ep_range, history["train_loss"], label="Train")
axes[0].plot(ep_range, history["val_loss"],   label="Val")
axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

axes[1].plot(ep_range, history["val_acc"])
axes[1].set_title("Val Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].set_ylim(0, 1)

axes[2].plot(fpr, tpr, lw=2, label=f"AUC={auc:.4f}")
axes[2].plot([0, 1], [0, 1], "k--", lw=1)
axes[2].set_title("ROC Curve (test)"); axes[2].set_xlabel("FPR"); axes[2].set_ylabel("TPR")
axes[2].legend(loc="lower right")

plt.tight_layout()
plt.savefig(CURVES_OUT, dpi=120)
print(f"\nCurves: {CURVES_OUT}")
print(f"Model: {MODEL_OUT}")

# ─── Comparison with 1D CNN ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Comparison CNN 1D (waveform) vs CNN 2D (spectrogram):")
print("  CNN 1D  — FP=7  FN=2  Accuracy=99.80%  AUC≈1.000")
print(f"  CNN 2D  — FP={cm[0,1]}  FN={cm[1,0]}  "
      f"Accuracy={100*(cm[0,0]+cm[1,1])/cm.sum():.2f}%  AUC={auc:.4f}")
