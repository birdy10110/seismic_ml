"""
analyze_errors.py
Analyzes CNN model errors on the test set (split=2 from HDF5).

Reconstructs which event folders correspond to the test set using the same
RNG seed (42) as 03_build_dataset.py, cross-references with the catalog to
get magnitude and depth, and analyzes waveform properties.

Outputs:
  data/dataset/error_analysis.png  ← waveforms of the 12 errors
  data/dataset/error_report.txt    ← detailed report
"""

import os
import glob
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from obspy import read, read_events, UTCDateTime
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

DEVICE     = "cpu"   # analysis on CPU is sufficient
BATCH_SIZE = 64
THRESHOLD  = 0.5

# ─── Model (same as 04_train_model.py) ────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, pool=4, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      padding=kernel // 2, bias=False),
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

class SeismicDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


# ─── Load HDF5 ────────────────────────────────────────────────────────────────

print("=" * 60)
print("CNN model error analysis")
print("=" * 60)

with h5py.File(config.DATASET_PATH, "r") as f:
    X     = f["X"][:]
    y     = f["y"][:]
    split = f["split"][:]

test_idx  = np.where(split == 2)[0]
X_test    = X[test_idx]
y_test    = y[test_idx]

print(f"\nTest set: {len(test_idx)} samples  "
      f"(signal={y_test.sum()}, noise={(y_test==0).sum()})")

# ─── Inference ────────────────────────────────────────────────────────────────

model = SeismicCNN(n_channels=3, n_samples=X.shape[2])
model.load_state_dict(torch.load(
    "data/dataset/best_model.pt", map_location=DEVICE, weights_only=True))
model.eval()

dataset    = SeismicDataset(X_test, y_test)
loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
all_probs  = []
all_preds  = []

with torch.no_grad():
    for xb, _ in loader:
        logits = model(xb)
        probs  = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_preds.extend((probs >= THRESHOLD).astype(int).tolist())

all_probs = np.array(all_probs)
all_preds = np.array(all_preds)

# Error indices within the test set
error_mask  = all_preds != y_test
error_local = np.where(error_mask)[0]   # index within X_test
error_global= test_idx[error_local]     # index in full HDF5

fp_mask = (all_preds == 1) & (y_test == 0)   # noise classified as signal
fn_mask = (all_preds == 0) & (y_test == 1)   # signal classified as noise

tp = int(((all_preds == 1) & (y_test == 1)).sum())
tn = int(((all_preds == 0) & (y_test == 0)).sum())
fp = int(fp_mask.sum())
fn = int(fn_mask.sum())

print(f"\nResults (threshold={THRESHOLD}):")
print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}  Total errors={fp+fn}")
print(f"  Accuracy : {(tp+tn)/len(y_test)*100:.2f}%")
print(f"  F1 macro : {2*tp/(2*tp+fp+fn):.4f}")


# ─── Reconstruct event→folder mapping using same RNG as 03 ───────────────────
# 03_build_dataset.py uses: rng_split = np.random.default_rng(42)
# and calls event_split(len(signal_events)), event_split(len(noise_events))
# in that order.
# signal_events includes ONLY folders that had ≥1 valid waveform.
# For magnitude analysis we iterate those folders directly.

SIGNAL_BASE = os.path.join(config.WAVEFORM_DIR, "signal")
NOISE_BASE  = os.path.join(config.WAVEFORM_DIR, "noise")

signal_folders = sorted(glob.glob(os.path.join(SIGNAL_BASE, "*")))
noise_folders  = sorted(glob.glob(os.path.join(NOISE_BASE,  "*")))

print(f"\nFolders found: {len(signal_folders)} signal, {len(noise_folders)} noise")

# Load catalog to get magnitude and depth
catalog = read_events(config.CATALOG_PATH)
# Index by timestamp (with ±60s tolerance)
cat_events = []
for ev in catalog:
    orig = ev.preferred_origin() or ev.origins[0]
    mag  = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
    cat_events.append({
        "time":  orig.time,
        "lat":   orig.latitude,
        "lon":   orig.longitude,
        "depth": (orig.depth or 0) / 1000,
        "mag":   mag.mag if mag else float("nan"),
    })

def folder_to_event_meta(folder_name):
    """Parses YYYYMMDD_HHMMSS and looks up the catalog."""
    try:
        dt = datetime.strptime(os.path.basename(folder_name), "%Y%m%d_%H%M%S")
        t  = UTCDateTime(dt)
        # Find closest event in catalog (±90s tolerance)
        best, best_dt = None, 9999
        for ev in cat_events:
            diff = abs(ev["time"] - t)
            if diff < best_dt:
                best_dt = diff
                best    = ev
        if best and best_dt < 90:
            return best
    except Exception:
        pass
    return None


# ─── Reconstruct signal split (same logic as 03_build_dataset.py) ────────────

rng_split = np.random.default_rng(42)

def event_split(n, train_frac=0.70, val_frac=0.15):
    idx     = rng_split.permutation(n)
    n_train = int(train_frac * n)
    n_val   = int(val_frac   * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

# Identify how many signal folders had valid waveforms
# (reproducing the minimum count: any mseed file)
valid_signal_folders = [f for f in signal_folders
                        if glob.glob(os.path.join(f, "*.mseed"))]
valid_noise_folders  = [f for f in noise_folders
                        if glob.glob(os.path.join(f, "*.mseed"))]

n_sig = len(valid_signal_folders)
n_noi = len(valid_noise_folders)

sig_train_ev, sig_val_ev, sig_test_ev = event_split(n_sig)
noi_train_ev, noi_val_ev, noi_test_ev = event_split(n_noi)

test_signal_folders = [valid_signal_folders[i] for i in sig_test_ev]
test_noise_folders  = [valid_noise_folders[i]  for i in noi_test_ev]

print(f"\nFolders in test: {len(test_signal_folders)} signal, {len(test_noise_folders)} noise")

# Get metadata for test signal events
test_signal_meta = []
for folder in test_signal_folders:
    meta = folder_to_event_meta(folder)
    test_signal_meta.append(meta)

# ─── Waveform properties of errors ───────────────────────────────────────────

def snr_db(wf):
    """SNR: second half vs first half of waveform (Z component)."""
    z = wf[0]
    half = len(z) // 2
    rms1 = np.sqrt(np.mean(z[:half]**2)) + 1e-12
    rms2 = np.sqrt(np.mean(z[half:]**2)) + 1e-12
    return 20 * np.log10(rms2 / rms1)

def mean_amp(wf):
    return float(np.mean(np.abs(wf[0])))

def dominant_freq(wf, fs=100.0):
    fft  = np.abs(np.fft.rfft(wf[0]))
    freqs = np.fft.rfftfreq(len(wf[0]), d=1/fs)
    return float(freqs[np.argmax(fft[1:])+1])

print("\n" + "=" * 60)
print("WAVEFORM PROPERTIES OF ERRORS")
print("=" * 60)

fp_indices = np.where(fp_mask)[0]
fn_indices = np.where(fn_mask)[0]

lines = []

print(f"\n--- False Positives (FP={fp}): noise classified as signal ---")
lines.append(f"False Positives (FP={fp}): noise classified as signal")
for i in fp_indices:
    wf   = X_test[i]
    prob = all_probs[i]
    snr  = snr_db(wf)
    amp  = mean_amp(wf)
    freq = dominant_freq(wf)
    msg  = (f"  Test[{i:4d}]  prob={prob:.3f}  SNR={snr:+.1f} dB  "
            f"mean_amp={amp:.2f}  dom_freq={freq:.1f} Hz")
    print(msg)
    lines.append(msg)

print(f"\n--- False Negatives (FN={fn}): signal classified as noise ---")
lines.append(f"\nFalse Negatives (FN={fn}): signal classified as noise")
for i in fn_indices:
    wf   = X_test[i]
    prob = all_probs[i]
    snr  = snr_db(wf)
    amp  = mean_amp(wf)
    freq = dominant_freq(wf)
    msg  = (f"  Test[{i:4d}]  prob={prob:.3f}  SNR={snr:+.1f} dB  "
            f"mean_amp={amp:.2f}  dom_freq={freq:.1f} Hz")
    print(msg)
    lines.append(msg)

# ─── Analysis by magnitude and depth (signal test) ───────────────────────────

print("\n" + "=" * 60)
print("ANALYSIS BY MAGNITUDE AND DEPTH (signal test)")
print("=" * 60)
lines.append("\n\nAnalysis by magnitude and depth")

# We need to know how many waveforms each test folder has
# to build the index→folder mapping
# (reproducing the logic from 03: one folder may contribute N stations)
from obspy import read as obspy_read
from typing import Dict, List

N_SAMPLES   = int(config.WINDOW_LENGTH_SEC * config.TARGET_SAMPLING_RATE)
COMPONENTS  = ["Z", "N", "E", "1", "2"]

def count_valid_stations(folder, is_signal=True):
    """Counts valid stations (3 components present) in a folder."""
    mseed_files = glob.glob(os.path.join(folder, "*.mseed"))
    stations: Dict[str, List[str]] = {}
    for f in mseed_files:
        base  = os.path.basename(f)
        parts = base.split(".")
        if len(parts) >= 2:
            key = f"{parts[0]}.{parts[1]}"
            stations.setdefault(key, []).append(f)

    count = 0
    for sta_key, files in stations.items():
        try:
            st = obspy_read(files[0])
            for f in files[1:]:
                st += obspy_read(f)
            st.merge(method=1, fill_value=0)
            # Check 3 components
            has_z = bool(st.select(component="Z"))
            has_n = bool(st.select(component="N") or st.select(component="1"))
            has_e = bool(st.select(component="E") or st.select(component="2"))
            if has_z and has_n and has_e:
                count += 1
        except Exception:
            continue
    return count

print("\nCounting valid stations per test folder (may take ~1 min)...")
signal_test_counts = []
for folder in test_signal_folders:
    n = count_valid_stations(folder, is_signal=True)
    signal_test_counts.append(n)

# Build mapping: test index (signal) → (folder, meta)
# The first sum(signal_test_counts) signal indices in test correspond
# to the stations of test_signal_folders in order
test_sig_map = []  # list of (folder, meta, local_idx)
for folder, meta, n_sta in zip(test_signal_folders, test_signal_meta, signal_test_counts):
    for _ in range(n_sta):
        test_sig_map.append((folder, meta))

# Signal indices in test (y_test==1)
sig_in_test = np.where(y_test == 1)[0]

print(f"  Signal waveforms in test (HDF5): {len(sig_in_test)}")
print(f"  Signal waveforms reconstructed : {len(test_sig_map)}")

# General magnitude/depth statistics for test
mags_test   = [m["mag"]   for _, m in test_sig_map if m is not None]
depths_test = [m["depth"] for _, m in test_sig_map if m is not None]

if mags_test:
    print(f"\n  Test magnitude: min={min(mags_test):.1f}  max={max(mags_test):.1f}"
          f"  mean={np.mean(mags_test):.2f}")
    print(f"  Test depth: min={min(depths_test):.1f}  max={max(depths_test):.1f}"
          f"  mean={np.mean(depths_test):.1f} km")
    lines.append(f"  Test magnitude: min={min(mags_test):.1f} max={max(mags_test):.1f} mean={np.mean(mags_test):.2f}")
    lines.append(f"  Test depth: min={min(depths_test):.1f} max={max(depths_test):.1f} mean={np.mean(depths_test):.1f} km")

# Metadata of FN (misclassified signals)
if fn_indices.size > 0 and len(test_sig_map) > 0:
    print(f"\n  False Negatives — event metadata:")
    lines.append(f"\n  False Negatives — metadata:")
    for rank, local_sig_idx in enumerate(fn_indices):
        sig_rank = int(np.where(sig_in_test == local_sig_idx)[0][0]) if local_sig_idx in sig_in_test else None
        if sig_rank is not None and sig_rank < len(test_sig_map):
            folder, meta = test_sig_map[sig_rank]
            folder_name  = os.path.basename(folder)
            if meta:
                msg = (f"    FN #{rank+1}: {folder_name}  M{meta['mag']:.1f}"
                       f"  depth={meta['depth']:.0f}km  lat={meta['lat']:.2f}"
                       f"  lon={meta['lon']:.2f}")
            else:
                msg = f"    FN #{rank+1}: {folder_name}  (no match in catalog)"
            print(msg)
            lines.append(msg)


# ─── Waveform visualization of errors ────────────────────────────────────────

n_errors = fp + fn
if n_errors > 0:
    fig, axes = plt.subplots(n_errors, 3, figsize=(15, 3 * n_errors))
    if n_errors == 1:
        axes = axes[np.newaxis, :]

    t = np.linspace(0, config.WINDOW_LENGTH_SEC, N_SAMPLES)
    comp_labels = ["Z", "N", "E"]
    row = 0

    for i in fp_indices:
        prob = all_probs[i]
        for c in range(3):
            ax = axes[row, c]
            ax.plot(t, X_test[i, c], lw=0.7, color="orange")
            ax.set_title(f"FP [{i}] comp={comp_labels[c]}"
                         f"  prob={prob:.3f}  SNR={snr_db(X_test[i]):+.1f}dB", fontsize=8)
            ax.set_xlabel("Time (s)", fontsize=7)
            ax.axvline(30, color="gray", ls="--", lw=0.8)
        row += 1

    for i in fn_indices:
        prob = all_probs[i]
        for c in range(3):
            ax = axes[row, c]
            ax.plot(t, X_test[i, c], lw=0.7, color="red")
            ax.set_title(f"FN [{i}] comp={comp_labels[c]}"
                         f"  prob={prob:.3f}  SNR={snr_db(X_test[i]):+.1f}dB", fontsize=8)
            ax.set_xlabel("Time (s)", fontsize=7)
            ax.axvline(30, color="gray", ls="--", lw=0.8)
        row += 1

    plt.suptitle(f"CNN model errors — {fp} FP (orange) + {fn} FN (red)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    out_png = "data/dataset/error_analysis.png"
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nError waveforms saved to: {out_png}")

# ─── Save report ──────────────────────────────────────────────────────────────

report_path = "data/dataset/error_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"CNN error analysis — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    f.write(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}\n\n")
    f.write("\n".join(lines))

print(f"Report saved to: {report_path}")
print("\nAnalysis complete.")
