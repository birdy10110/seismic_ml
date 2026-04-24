"""
analyze_errors.py
Analiza los errores del modelo CNN en el test set (split=2 del HDF5).

Reconstruye qué carpetas de eventos corresponden al test usando la misma
semilla RNG (42) que 03_build_dataset.py, cruza con el catálogo para
obtener magnitud y profundidad, y analiza propiedades de las waveforms.

Salidas:
  data/dataset/error_analysis.png  ← waveforms de los 12 errores
  data/dataset/error_report.txt    ← reporte detallado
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

DEVICE     = "cpu"   # análisis en CPU es suficiente
BATCH_SIZE = 64
THRESHOLD  = 0.5

# ─── Modelo (igual que 04_train_model.py) ────────────────────────────────────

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


# ─── Cargar HDF5 ─────────────────────────────────────────────────────────────

print("=" * 60)
print("Análisis de errores del modelo CNN")
print("=" * 60)

with h5py.File(config.DATASET_PATH, "r") as f:
    X     = f["X"][:]
    y     = f["y"][:]
    split = f["split"][:]

test_idx  = np.where(split == 2)[0]
X_test    = X[test_idx]
y_test    = y[test_idx]

print(f"\nTest set: {len(test_idx)} muestras  "
      f"(señal={y_test.sum()}, ruido={(y_test==0).sum()})")

# ─── Inferencia ──────────────────────────────────────────────────────────────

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

# Índices de errores dentro del test set
error_mask  = all_preds != y_test
error_local = np.where(error_mask)[0]   # índice dentro de X_test
error_global= test_idx[error_local]     # índice en el HDF5 completo

fp_mask = (all_preds == 1) & (y_test == 0)   # ruido clasificado como señal
fn_mask = (all_preds == 0) & (y_test == 1)   # señal clasificada como ruido

tp = int(((all_preds == 1) & (y_test == 1)).sum())
tn = int(((all_preds == 0) & (y_test == 0)).sum())
fp = int(fp_mask.sum())
fn = int(fn_mask.sum())

print(f"\nResultados (threshold={THRESHOLD}):")
print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}  Total errores={fp+fn}")
print(f"  Accuracy : {(tp+tn)/len(y_test)*100:.2f}%")
print(f"  F1 macro : {2*tp/(2*tp+fp+fn):.4f}")


# ─── Reconstruir mapeo evento→carpeta usando misma RNG que 03 ────────────────
# 03_build_dataset.py usa: rng_split = np.random.default_rng(42)
# y llama event_split(len(signal_events)), event_split(len(noise_events))
# en ese orden.
# signal_events incluye SOLO carpetas que tuvieron ≥1 waveform válido.
# Para el análisis por magnitud recorremos esas carpetas directamente.

SIGNAL_BASE = os.path.join(config.WAVEFORM_DIR, "signal")
NOISE_BASE  = os.path.join(config.WAVEFORM_DIR, "noise")

signal_folders = sorted(glob.glob(os.path.join(SIGNAL_BASE, "*")))
noise_folders  = sorted(glob.glob(os.path.join(NOISE_BASE,  "*")))

print(f"\nCarpetas encontradas: {len(signal_folders)} señal, {len(noise_folders)} ruido")

# Cargar catálogo para obtener magnitud y profundidad
catalog = read_events(config.CATALOG_PATH)
# Índice por timestamp (con tolerancia ±60s)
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
    """Parsea YYYYMMDD_HHMMSS y busca en el catálogo."""
    try:
        dt = datetime.strptime(os.path.basename(folder_name), "%Y%m%d_%H%M%S")
        t  = UTCDateTime(dt)
        # Buscar evento más cercano en el catálogo (tolerancia ±90s)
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


# ─── Reconstruir split de señal (misma lógica que 03_build_dataset.py) ───────

rng_split = np.random.default_rng(42)

def event_split(n, train_frac=0.70, val_frac=0.15):
    idx     = rng_split.permutation(n)
    n_train = int(train_frac * n)
    n_val   = int(val_frac   * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

# Identificar cuántas carpetas de señal tuvieron waveforms válidos
# (reproducimos el conteo mínimo: any mseed file)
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

print(f"\nFolders en test: {len(test_signal_folders)} señal, {len(test_noise_folders)} ruido")

# Obtener metadata de los eventos de señal en test
test_signal_meta = []
for folder in test_signal_folders:
    meta = folder_to_event_meta(folder)
    test_signal_meta.append(meta)

# ─── Propiedades de las waveforms de errores ─────────────────────────────────

def snr_db(wf):
    """SNR: segunda mitad vs primera mitad del waveform (componente Z)."""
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
print("PROPIEDADES DE LAS WAVEFORMS DE ERROR")
print("=" * 60)

fp_indices = np.where(fp_mask)[0]
fn_indices = np.where(fn_mask)[0]

lines = []

print(f"\n--- Falsos Positivos (FP={fp}): ruido clasificado como señal ---")
lines.append(f"Falsos Positivos (FP={fp}): ruido clasificado como señal")
for i in fp_indices:
    wf   = X_test[i]
    prob = all_probs[i]
    snr  = snr_db(wf)
    amp  = mean_amp(wf)
    freq = dominant_freq(wf)
    msg  = (f"  Test[{i:4d}]  prob={prob:.3f}  SNR={snr:+.1f} dB  "
            f"amp_media={amp:.2f}  freq_dom={freq:.1f} Hz")
    print(msg)
    lines.append(msg)

print(f"\n--- Falsos Negativos (FN={fn}): señal clasificada como ruido ---")
lines.append(f"\nFalsos Negativos (FN={fn}): señal clasificada como ruido")
for i in fn_indices:
    wf   = X_test[i]
    prob = all_probs[i]
    snr  = snr_db(wf)
    amp  = mean_amp(wf)
    freq = dominant_freq(wf)
    msg  = (f"  Test[{i:4d}]  prob={prob:.3f}  SNR={snr:+.1f} dB  "
            f"amp_media={amp:.2f}  freq_dom={freq:.1f} Hz")
    print(msg)
    lines.append(msg)

# ─── Análisis por magnitud y profundidad (señal test) ────────────────────────

print("\n" + "=" * 60)
print("ANÁLISIS POR MAGNITUD Y PROFUNDIDAD (señal test)")
print("=" * 60)
lines.append("\n\nAnálisis por magnitud y profundidad")

# Necesitamos saber cuántos waveforms tiene cada carpeta en el test
# para construir el mapeo índice→carpeta
# (reproducimos la lógica de 03: una carpeta puede aportar N estaciones)
from obspy import read as obspy_read
from typing import Dict, List

N_SAMPLES   = int(config.WINDOW_LENGTH_SEC * config.TARGET_SAMPLING_RATE)
COMPONENTS  = ["Z", "N", "E", "1", "2"]

def count_valid_stations(folder, is_signal=True):
    """Cuenta estaciones válidas (3 componentes presentes) en una carpeta."""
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
            # Verificar 3 componentes
            has_z = bool(st.select(component="Z"))
            has_n = bool(st.select(component="N") or st.select(component="1"))
            has_e = bool(st.select(component="E") or st.select(component="2"))
            if has_z and has_n and has_e:
                count += 1
        except Exception:
            continue
    return count

print("\nContando estaciones válidas por carpeta test (puede tomar ~1 min)...")
signal_test_counts = []
for folder in test_signal_folders:
    n = count_valid_stations(folder, is_signal=True)
    signal_test_counts.append(n)

# Construir mapeo: índice test (señal) → (carpeta, meta)
# Los primeros sum(signal_test_counts) índices de señal en el test corresponden
# a las estaciones de test_signal_folders en orden
test_sig_map = []  # lista de (carpeta, meta, idx_local)
for folder, meta, n_sta in zip(test_signal_folders, test_signal_meta, signal_test_counts):
    for _ in range(n_sta):
        test_sig_map.append((folder, meta))

# Índices de señal en el test (y_test==1)
sig_in_test = np.where(y_test == 1)[0]

print(f"  Waveforms señal en test (HDF5): {len(sig_in_test)}")
print(f"  Waveforms señal reconstruidos : {len(test_sig_map)}")

# Estadísticas generales de magnitud/profundidad del test
mags_test   = [m["mag"]   for _, m in test_sig_map if m is not None]
depths_test = [m["depth"] for _, m in test_sig_map if m is not None]

if mags_test:
    print(f"\n  Magnitud test: min={min(mags_test):.1f}  max={max(mags_test):.1f}"
          f"  media={np.mean(mags_test):.2f}")
    print(f"  Profundidad test: min={min(depths_test):.1f}  max={max(depths_test):.1f}"
          f"  media={np.mean(depths_test):.1f} km")
    lines.append(f"  Magnitud test: min={min(mags_test):.1f} max={max(mags_test):.1f} media={np.mean(mags_test):.2f}")
    lines.append(f"  Profundidad test: min={min(depths_test):.1f} max={max(depths_test):.1f} media={np.mean(depths_test):.1f} km")

# Metadata de los FN (señales mal clasificadas)
if fn_indices.size > 0 and len(test_sig_map) > 0:
    print(f"\n  Falsos Negativos — metadata de evento:")
    lines.append(f"\n  Falsos Negativos — metadata:")
    for rank, local_sig_idx in enumerate(fn_indices):
        # local_sig_idx es índice dentro de X_test
        # necesitamos saber qué posición ocupa dentro de los signal_test
        sig_rank = int(np.where(sig_in_test == local_sig_idx)[0][0]) if local_sig_idx in sig_in_test else None
        if sig_rank is not None and sig_rank < len(test_sig_map):
            folder, meta = test_sig_map[sig_rank]
            folder_name  = os.path.basename(folder)
            if meta:
                msg = (f"    FN #{rank+1}: {folder_name}  M{meta['mag']:.1f}"
                       f"  prof={meta['depth']:.0f}km  lat={meta['lat']:.2f}"
                       f"  lon={meta['lon']:.2f}")
            else:
                msg = f"    FN #{rank+1}: {folder_name}  (sin match en catálogo)"
            print(msg)
            lines.append(msg)


# ─── Visualización de waveforms de errores ───────────────────────────────────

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
            ax.set_xlabel("Tiempo (s)", fontsize=7)
            ax.axvline(30, color="gray", ls="--", lw=0.8)
        row += 1

    for i in fn_indices:
        prob = all_probs[i]
        for c in range(3):
            ax = axes[row, c]
            ax.plot(t, X_test[i, c], lw=0.7, color="red")
            ax.set_title(f"FN [{i}] comp={comp_labels[c]}"
                         f"  prob={prob:.3f}  SNR={snr_db(X_test[i]):+.1f}dB", fontsize=8)
            ax.set_xlabel("Tiempo (s)", fontsize=7)
            ax.axvline(30, color="gray", ls="--", lw=0.8)
        row += 1

    plt.suptitle(f"Errores del modelo CNN — {fp} FP (naranja) + {fn} FN (rojo)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    out_png = "data/dataset/error_analysis.png"
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nWaveforms de errores guardados en: {out_png}")

# ─── Guardar reporte ─────────────────────────────────────────────────────────

report_path = "data/dataset/error_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"Análisis de errores CNN — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    f.write(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}\n\n")
    f.write("\n".join(lines))

print(f"Reporte guardado en: {report_path}")
print("\nAnálisis completado.")
