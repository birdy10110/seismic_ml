"""
06_cred_comparison.py
CRED-style figures: ground truth vs CNN prediction comparison.

DATA SOURCES:
  - Waveforms  : MiniSEED from data/waveforms/signal/ and noise/ (360 s per event)
  - Ground Truth: P arrival from ISC Bulletin (data/catalog/phase_picks.json)
                  → if no P pick for that station, fallback to USGS origin
                  → GT jumps at P arrival, NOT at origin — consistent with
                    the spectrogram (energy appears when P wave arrives)
  - Prediction: 60s sliding window with 2s stride over the full stream
                → probability plotted at the START of each window

3 panels:
  Panel 1 : TP — signal correctly detected (with ISC P pick)
  Panel 2 : TN — noise correctly rejected (MiniSEED noise)
  Panel 3 : FP — noise confused with seismic signal (MiniSEED noise, p≥0.5)
             If no FP in MiniSEED → FN: missed seismic signal

Output: data/dataset/cred_comparison.png
"""

import sys
import warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from scipy.signal import butter, sosfilt, spectrogram as scipy_spectrogram
from scipy.signal import resample_poly, welch
from math import gcd
import json
import h5py

try:
    from obspy import read
except ImportError:
    print("ERROR: pip install obspy"); sys.exit(1)

import config

# ─── Parameters ───────────────────────────────────────────────────────────────
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH   = "data/dataset/best_model.pt"
SIGNAL_DIR   = Path("data/waveforms/signal")
NOISE_DIR    = Path("data/waveforms/noise")
PICKS_PATH   = Path("data/catalog/phase_picks.json")
DATASET_PATH = config.DATASET_PATH
OUT_PATH     = "data/dataset/cred_comparison_white.png"

SR           = int(config.TARGET_SAMPLING_RATE)
WIN_SEC      = config.WINDOW_LENGTH_SEC
WIN_SAMP     = WIN_SEC * SR
PRE_SEC      = config.PRE_ORIGIN_SEC   # 60 s — pre-origin in MiniSEED stream
STRIDE       = 2                       # sliding window stride (s)
FREQMIN      = config.FREQMIN
FREQMAX      = config.FREQMAX
DISPLAY_SEC  = 240   # clip to 240 s — avoids GT looking "too long"

print("=" * 60)
print("CRED Comparison — 3 panels")
print("=" * 60)
print(f"Device      : {DEVICE}")
print(f"Ground truth: P arrival (ISC) → fallback USGS origin")
print(f"Prediction  : {WIN_SEC}s window · {STRIDE}s stride · t=window start")

# ─── ISC Picks ────────────────────────────────────────────────────────────────
picks_db = {}
if PICKS_PATH.exists():
    with open(PICKS_PATH, "r", encoding="utf-8") as f:
        picks_db = json.load(f)
    print(f"ISC picks   : {len(picks_db)} events loaded")

# ─── Model ────────────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, pool=4, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_ch), nn.ReLU(),
            nn.MaxPool1d(pool), nn.Dropout(dropout))
    def forward(self, x): return self.block(x)

class SeismicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3,   32, kernel=11, pool=4),
            ConvBlock(32,  64, kernel=7,  pool=4),
            ConvBlock(64, 128, kernel=5,  pool=3),
            ConvBlock(128,256, kernel=3,  pool=5))
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 64), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(64, 1))
    def forward(self, x):
        return self.head(self.gap(self.encoder(x))).squeeze(1)

model = SeismicCNN().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Model       : loaded\n")

# ─── Helpers ──────────────────────────────────────────────────────────────────
def preproc(data, sr_orig):
    data = data.astype(np.float32) - np.mean(data)
    if int(sr_orig) != SR:
        g    = gcd(SR, int(sr_orig))
        data = resample_poly(data, SR // g, int(sr_orig) // g).astype(np.float32)
    n       = len(data)
    tap_len = max(1, int(0.05 * n))
    win     = np.hanning(2 * tap_len)
    data[:tap_len]  *= win[:tap_len]
    data[-tap_len:] *= win[tap_len:]
    nyq = SR / 2.0
    sos = butter(4, [FREQMIN / nyq, FREQMAX / nyq], btype="band", output="sos")
    return sosfilt(sos, data).astype(np.float32)


def cargar_evento(folder):
    """Returns (z, n, e, sta, p_stream_sec, s_stream_sec) or Nones on failure."""
    by_sta = defaultdict(dict)
    for f in folder.glob("*.mseed"):
        parts = f.stem.split(".")
        if len(parts) < 4:
            continue
        sta_key = f"{parts[0]}.{parts[1]}"
        ch = parts[3].split("__")[0]
        if   ch.endswith("Z"):           by_sta[sta_key]["Z"] = f
        elif ch.endswith(("N", "1")):    by_sta[sta_key]["N"] = f
        elif ch.endswith(("E", "2")):    by_sta[sta_key]["E"] = f

    ev_picks = picks_db.get(folder.name, {})

    for sta, chs in sorted(by_sta.items()):
        if not all(k in chs for k in ("Z", "N", "E")):
            continue
        try:
            trZ = read(str(chs["Z"]))[0]
            trN = read(str(chs["N"]))[0]
            trE = read(str(chs["E"]))[0]
            sr  = trZ.stats.sampling_rate
            z   = preproc(trZ.data, sr)
            n   = preproc(trN.data, sr)
            e   = preproc(trE.data, sr)
            ml  = min(len(z), len(n), len(e))
            if ml < WIN_SAMP:
                continue

            # Look up P/S picks for this station
            sta_picks = ev_picks.get(sta, {})
            if not sta_picks:
                for av_key, av_picks in ev_picks.items():
                    if av_key.split(".")[-1] == sta.split(".")[-1]:
                        sta_picks = av_picks
                        break

            p_stream = sta_picks.get("P_stream")  # segundos dentro del stream
            s_stream = sta_picks.get("S_stream")

            return z[:ml], n[:ml], e[:ml], sta, p_stream, s_stream
        except Exception:
            continue
    return None, None, None, None, None, None


def sliding_probs(z, n, e):
    """Sliding window: p(t) = decision for the window that ENDS at t.

    Why window END?
      The model makes its decision AFTER seeing the full 60s.
      With window START, p(t=60s) would correspond to window [60,120s] which
      already contains the P wave (arriving at t=87s), making the model "detect"
      27s before the energy appears in the spectrogram → incoherent.
      With window END, p(t=120s) = window [60,120s]: detection always AFTER
      the energy enters → coherent with the spectrogram.
    """
    stride_samp = STRIDE * SR
    t_ends, probs = [], []
    with torch.no_grad():
        i = 0
        while i + WIN_SAMP <= len(z):
            w   = np.stack([z[i:i+WIN_SAMP], n[i:i+WIN_SAMP], e[i:i+WIN_SAMP]])
            rms = np.sqrt(np.mean(w[:, :1000]**2, axis=1, keepdims=True)) + 1e-9
            w   = np.clip(w / rms, -50, 50)
            xb  = torch.tensor(w[None], dtype=torch.float32).to(DEVICE)
            probs.append(torch.sigmoid(model(xb)).item())
            t_ends.append((i + WIN_SAMP) / SR)   # END of window
            i += stride_samp
    return np.array(t_ends), np.array(probs)


def compute_spectrogram(sig, t_offset=0.0):
    f, t, S = scipy_spectrogram(sig, fs=SR, nperseg=256,
                                 noverlap=224, scaling="density")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f, t + t_offset, np.log10(S + 1e-12)


# ─── Build the 3 cases ────────────────────────────────────────────────────────
rng   = np.random.default_rng(42)
cases = []

# Panel 1: TP with ISC P pick (preferred) or without pick ────────────────────
print("[Panel 1] Searching for TP — preference to events with ISC P pick...")
all_signal = sorted(SIGNAL_DIR.iterdir())
# Sort: events with picks first
with_picks    = [f for f in all_signal if f.name in picks_db]
without_picks = [f for f in all_signal if f.name not in picks_db]
folders_tp    = list(rng.permutation(with_picks)) + list(rng.permutation(without_picks))

for folder in folders_tp:
    z, n, e, sta, p_s, s_s = cargar_evento(folder)
    if z is None:
        continue
    t_c, probs = sliding_probs(z, n, e)
    p_max = float(probs.max())
    if p_max < 0.5:
        continue
    gt_onset = p_s if p_s is not None else float(PRE_SEC)
    pick_src = f"P_ISC={p_s:.1f}s" if p_s is not None else f"USGS origin={PRE_SEC}s (no ISC pick)"
    cases.append(dict(
        label      = "TP — Correct Detection",
        tipo       = "TP",
        z=z, n=n, e=e,
        t_c=t_c, probs=probs,
        origin_sec = float(PRE_SEC),
        gt_onset   = gt_onset,
        p_sec      = p_s,
        s_sec      = s_s,
        event_id   = f"{folder.name}  [{sta}]  GT: {pick_src}",
        p_max      = p_max,
    ))
    print(f"  ✓ {folder.name}  sta={sta}  p_max={p_max:.3f}  {pick_src}")
    break

# Panel 2: TN — confirmed ambient noise (HDF5) ───────────────────────────────
# Ecuador is very active: MiniSEED noise files often contain earthquakes from other
# regions. We use the HDF5 test set (60s windows verified during training)
# to guarantee a TN with p≈0: real ambient noise without seismic contamination.
print("[Panel 2] Searching for clean TN in HDF5 test set...")
with h5py.File(DATASET_PATH, "r") as f:
    X_all    = f["X"][:]
    y_all    = f["y"][:]
    split_all= f["split"][:]

test_idx = np.where(split_all == 2)[0]
X_test   = X_all[test_idx]
y_test   = y_all[test_idx]

# Quick inference over test set to find TN with lowest p
with torch.no_grad():
    probs_test = []
    for i in range(0, len(X_test), 256):
        xb = torch.tensor(X_test[i:i+256], dtype=torch.float32).to(DEVICE)
        probs_test.extend(torch.sigmoid(model(xb)).cpu().numpy().tolist())
probs_test = np.array(probs_test)

tn_mask   = (y_test == 0) & (probs_test < 0.05)   # confirmed noise, very low p
tn_sorted = np.argsort(probs_test[tn_mask])        # lowest first
tn_ids    = np.where(tn_mask)[0][tn_sorted[:5]]    # top-5 most confident

chosen_tn = tn_ids[0]
z_tn, n_tn, e_tn = X_test[chosen_tn]
t_c_tn, probs_tn = sliding_probs(z_tn, n_tn, e_tn)

cases.append(dict(
    label      = "TN — Ambient Noise (correctly rejected)",
    tipo       = "TN",
    z=z_tn, n=n_tn, e=e_tn,
    t_c=t_c_tn, probs=probs_tn,
    origin_sec = None,   # ventana HDF5: no hay referencia de origen en el display
    gt_onset   = None,   # GT=0 en toda la ventana
    p_sec      = None,
    s_sec      = None,
    event_id   = (f"HDF5 test sample #{chosen_tn}  "
                  f"GT: ambient noise (stream 1h before event)  "
                  f"p_model={probs_test[chosen_tn]:.4f}"),
    p_max      = float(probs_test[chosen_tn]),
))
print(f"  ✓ HDF5 TN sample #{chosen_tn}  p={probs_test[chosen_tn]:.5f}")

# Panel 3: FP — noise confused with signal (MiniSEED) ───────────────────────
print("[Panel 3] Searching for FP in MiniSEED noise (p≥0.5)...")
fp_found = False
for folder in rng.permutation(sorted(NOISE_DIR.iterdir())):
    z, n, e, sta, _, _ = cargar_evento(folder)
    if z is None:
        continue
    t_c, probs = sliding_probs(z, n, e)
    if float(probs.max()) < 0.5:
        continue   # no FP here

    cases.append(dict(
        label      = "FP — False Alarm (noise → model says seismic)",
        tipo       = "FP",
        z=z, n=n, e=e,
        t_c=t_c, probs=probs,
        origin_sec = float(PRE_SEC),
        gt_onset   = None,              # GT=0 (es ruido real)
        p_sec      = None,
        s_sec      = None,
        event_id   = f"{folder.name}  [{sta}]  GT: noise — false prob={probs.max():.3f}",
        p_max      = float(probs.max()),
    ))
    print(f"  ✓ {folder.name}  sta={sta}  p_max={probs.max():.3f}  (FP)")
    fp_found = True
    break

if not fp_found:
    print("  No FP in MiniSEED. Searching for FN (missed signal)...")
    for folder in rng.permutation(sorted(SIGNAL_DIR.iterdir())):
        z, n, e, sta, p_s, s_s = cargar_evento(folder)
        if z is None:
            continue
        t_c, probs = sliding_probs(z, n, e)
        if float(probs.max()) >= 0.5:
            continue   # detected → not FN
        gt_onset = p_s if p_s is not None else float(PRE_SEC)
        pick_src = f"P_ISC={p_s:.1f}s" if p_s is not None else f"origin={PRE_SEC}s"
        cases.append(dict(
            label      = "FN — Missed Signal",
            tipo       = "FN",
            z=z, n=n, e=e,
            t_c=t_c, probs=probs,
            origin_sec = float(PRE_SEC),
            gt_onset   = gt_onset,
            p_sec      = p_s,
            s_sec      = s_s,
            event_id   = f"{folder.name}  [{sta}]  GT: {pick_src}",
            p_max      = float(probs.max()),
        ))
        print(f"  ✓ FN: {folder.name}  p_max={probs.max():.3f}")
        break

print(f"\nPanels ready: {len(cases)}\n")

# ─── Visual palette (white background) ────────────────────────────────────────
BG        = "#ffffff"      # fondo principal
BG_AX     = "#f4f6f9"      # fondo de ejes
BG_PANEL  = "#eaecf0"      # fondo de separador entre paneles
COL_Z     = "#1565c0"      # dark blue
COL_N     = "#1b6b3a"      # dark green
COL_E     = "#c2410c"      # dark orange
COL_ORIG  = "#b45309"      # dark amber: USGS origin
COL_P     = "#1d4ed8"      # dark blue: ISC P arrival
COL_S     = "#92400e"      # dark amber: ISC S arrival
COL_GT    = "#065f46"      # dark emerald: ground truth signal
COL_DET   = "#b91c1c"      # dark red: detectado
COL_NDET  = "#1e40af"      # dark blue: no detectado
COL_THOLD = "#9ca3af"      # gray: umbral
COL_ENV   = "#d97706"      # amber: RMS envelope

TIPO_COLOR  = {"TP": "#34d399", "TN": "#60a5fa", "FP": "#f87171", "FN": "#fb923c"}
TIPO_LABEL  = {
    "TP": "TRUE POSITIVE — Earthquake correctly detected",
    "TN": "TRUE NEGATIVE — Ambient noise correctly rejected",
    "FP": "FALSE POSITIVE — Noise misclassified as seismic",
    "FN": "FALSE NEGATIVE — Earthquake missed by model",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size":   10,
    "axes.labelcolor": "#374151",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "axes.edgecolor": "#d1d5db",
})

# Font-size constants — change here to rescale everything at once
FS_BADGE  = 13    # case-type badge
FS_PMAX   = 11    # p_max info box
FS_LABEL  = 9.5   # axis ylabels
FS_TICK   = 9     # tick labels
FS_TOPLAB = 8.5   # vertical line top labels (P, S, Origin)
FS_ANNOT  = 8.5   # onset / first-detection annotations
FS_BAND   = 8     # frequency band labels on spectrogram
FS_NOTE   = 8     # broadband / flat-energy note
FS_LEGEND = 8     # legend entries
FS_XLABEL = 9     # x-axis label
FS_PSD    = 7.5   # PSD sidebar label


def rms_envelope(sig, sr, win_sec=3.0):
    """RMS envelope with a sliding window of win_sec seconds."""
    w = max(1, int(win_sec * sr))
    t, env = [], []
    for i in range(0, len(sig) - w, w // 4):
        t.append((i + w / 2) / sr)
        env.append(np.sqrt(np.mean(sig[i:i+w]**2)))
    return np.array(t), np.array(env)


def psd_profile(sig, sr):
    """Mean PSD in Hz for side profile."""
    f, p = welch(sig, fs=sr, nperseg=min(512, len(sig)//4))
    return f, 10 * np.log10(p + 1e-30)


def draw_vertical(ax, x, color, lw=1.4, ls="-", alpha=1.0, zorder=8):
    if x is not None and np.isfinite(x):
        ax.axvline(x, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder)


def top_label(ax, x, text, color, y_frac=0.97, side="right", fontsize=None):
    fontsize = fontsize or FS_TOPLAB
    """Place a short label at the top edge of an axis, next to a vertical line.
    side='right' puts text to the right of x; side='left' to the left."""
    if x is None or not np.isfinite(x):
        return
    ha = "left" if side == "right" else "right"
    dx = 1.5 if side == "right" else -1.5
    ax.annotate(text,
                xy=(x, y_frac), xycoords=("data", "axes fraction"),
                xytext=(dx, 0), textcoords="offset points",
                fontsize=fontsize, color=color, va="center", ha=ha,
                fontweight="bold", zorder=12)


def draw_panel(fig, outer_spec, case, panel_idx):
    tipo       = case["tipo"]
    accent     = TIPO_COLOR[tipo]
    z0, n0, e0 = case["z"], case["n"], case["e"]
    t_c0, probs0 = case["t_c"], case["probs"]
    origin_sec   = case["origin_sec"]
    gt_onset     = case["gt_onset"]
    p_sec        = case.get("p_sec")
    s_sec        = case.get("s_sec")
    t_wave0      = np.arange(len(z0)) / SR

    n_d = min(len(z0), DISPLAY_SEC * SR)
    z, n, e  = z0[:n_d], n0[:n_d], e0[:n_d]
    t_wave   = t_wave0[:n_d]
    mask_tc  = t_c0 <= DISPLAY_SEC
    t_c      = t_c0[mask_tc]
    probs    = probs0[mask_tc]
    xlim     = (t_wave[0], t_wave[-1])
    xspan    = xlim[1] - xlim[0]

    inner = gridspec.GridSpecFromSubplotSpec(
        4, 2, subplot_spec=outer_spec,
        hspace=0.06, wspace=0.03,
        width_ratios=[1, 0.09],
        height_ratios=[1.8, 1.1, 0.58, 0.80],
    )
    ax_w   = fig.add_subplot(inner[0, 0])
    ax_s   = fig.add_subplot(inner[1, 0])
    ax_psd = fig.add_subplot(inner[1, 1])
    ax_gt  = fig.add_subplot(inner[2, 0])
    ax_p   = fig.add_subplot(inner[3, 0])
    for row in [0, 2, 3]:
        fig.add_subplot(inner[row, 1]).set_visible(False)

    def style(ax, bottom=False):
        ax.set_facecolor(BG_AX)
        ax.set_xlim(*xlim)
        for sp in ax.spines.values():
            sp.set_edgecolor("#d1d5db"); sp.set_linewidth(0.7)
        ax.tick_params(labelbottom=bottom, colors="#374151",
                       labelsize=FS_TICK, length=3, width=0.6)
        ax.grid(True, axis="x", color="#e5e7eb", lw=0.4, ls="--", zorder=0)

    # ── Row 1: Waveforms + RMS envelope ──────────────────────────────────
    scale = max(np.max(np.abs(z)), np.max(np.abs(n)), np.max(np.abs(e)), 1e-9)
    off   = 2.4
    for sig, col, lbl, offset in [
        (z, COL_Z, "Z", 2*off),
        (n, COL_N, "N",   off),
        (e, COL_E, "E",     0),
    ]:
        ax_w.plot(t_wave, sig/scale + offset, color=col,
                  lw=0.75, alpha=0.92, label=lbl, zorder=4)
        t_env, env = rms_envelope(sig/scale, SR, win_sec=2.0)
        t_env = t_env[t_env <= t_wave[-1]]; env = env[:len(t_env)]
        ax_w.fill_between(t_env, offset - env, offset + env,
                          color=col, alpha=0.10, zorder=3)

    # Vertical lines
    draw_vertical(ax_w, origin_sec, COL_ORIG, lw=1.5, ls="--")
    draw_vertical(ax_w, p_sec,      COL_P,    lw=1.8)
    draw_vertical(ax_w, s_sec,      COL_S,    lw=1.5)

    # Labels at staggered y-fractions to avoid overlap
    # P and S may be close — put them at slightly different heights
    if origin_sec is not None:
        top_label(ax_w, origin_sec, f"Origin {origin_sec:.0f}s",
                  COL_ORIG, y_frac=0.95, side="right")
    if p_sec is not None:
        top_label(ax_w, p_sec, f"P {p_sec:.0f}s",
                  COL_P, y_frac=0.82, side="right")
    if s_sec is not None:
        top_label(ax_w, s_sec, f"S {s_sec:.0f}s",
                  COL_S, y_frac=0.82, side="right")

    # Badge top-left
    ax_w.text(0.01, 0.985, TIPO_LABEL[tipo],
              transform=ax_w.transAxes, fontsize=FS_BADGE, fontweight="bold",
              color=accent, va="top", ha="left", zorder=14,
              bbox=dict(facecolor=BG_AX, edgecolor=accent, lw=1.2,
                        boxstyle="round,pad=0.3", alpha=0.92))
    # p_max top-right
    ax_w.text(0.99, 0.985, f"p_max = {case['p_max']:.3f}",
              transform=ax_w.transAxes, fontsize=FS_PMAX, fontweight="bold",
              color=accent, va="top", ha="right", zorder=14,
              bbox=dict(facecolor=BG_AX, edgecolor="#1f2d3d",
                        boxstyle="round,pad=0.25", alpha=0.88))

    ax_w.set_yticks([0, off, 2*off])
    ax_w.set_yticklabels(["E", "N", "Z"], fontsize=FS_TICK + 1,
                          color="#374151", fontweight="bold")
    ax_w.set_ylim(-0.9, 6.5)
    ax_w.set_ylabel("Amplitude\n(norm.)", fontsize=FS_LABEL,
                    color="#374151", labelpad=4)
    style(ax_w)

    # ── Row 2: Spectrogram ────────────────────────────────────────────────
    f_s, t_s, log_s = compute_spectrogram(z)
    mask_f = f_s <= FREQMAX + 2
    vmin = np.percentile(log_s[mask_f], 3)
    vmax = np.percentile(log_s[mask_f], 99)
    ax_s.pcolormesh(t_s, f_s[mask_f], log_s[mask_f],
                    shading="auto", cmap="magma",
                    norm=Normalize(vmin=vmin, vmax=vmax), zorder=2)

    # Frequency bands — labels on the RIGHT margin to avoid overlap with content
    ax_s.axhspan(FREQMIN, 5,  color="#bfdbfe", alpha=0.35, zorder=1)
    ax_s.axhspan(5,       15, color="#bbf7d0", alpha=0.30, zorder=1)
    ax_s.text(0.985, 2.8, "LP / Volcanic (1–5 Hz)",
              color="#1d4ed8", fontsize=FS_BAND, va="center", ha="right",
              zorder=6, transform=ax_s.get_yaxis_transform())
    ax_s.text(0.985, 9.5, "Tectonic (5–15 Hz)",
              color="#15803d", fontsize=FS_BAND, va="center", ha="right",
              zorder=6, transform=ax_s.get_yaxis_transform())

    draw_vertical(ax_s, origin_sec, COL_ORIG, lw=1.4, ls="--")
    draw_vertical(ax_s, p_sec,      COL_P,    lw=1.9)
    draw_vertical(ax_s, s_sec,      COL_S,    lw=1.5)

    # P / S labels at top edge — staggered to avoid overlap
    top_label(ax_s, p_sec, "P",    COL_P, y_frac=0.93, side="right")
    top_label(ax_s, s_sec, "S",    COL_S, y_frac=0.93, side="right")
    top_label(ax_s, origin_sec, "", COL_ORIG, y_frac=0.93)  # line only

    # Center annotation: broadband burst or flat noise
    note_txt = ("Broadband energy burst  →  P arrival"
                if gt_onset is not None
                else "Flat, low energy  →  ambient noise")
    note_col = COL_P if gt_onset is not None else "#6b7280"
    ax_s.text(0.50, 0.10, note_txt,
              transform=ax_s.transAxes, fontsize=FS_NOTE, ha="center", va="bottom",
              color=note_col, zorder=7,
              bbox=dict(facecolor="#e0e7ef", edgecolor="none",
                        boxstyle="round,pad=0.25", alpha=0.85))

    ax_s.set_ylim(FREQMIN, FREQMAX)
    ax_s.set_ylabel("Freq (Hz)", fontsize=FS_LABEL, color="#374151", labelpad=4)
    style(ax_s)

    # ── PSD sidebar ───────────────────────────────────────────────────────
    f_psd, p_psd = psd_profile(z, SR)
    mask_psd = (f_psd >= FREQMIN) & (f_psd <= FREQMAX)
    p_norm = p_psd[mask_psd]
    p_norm = (p_norm - p_norm.min()) / (p_norm.ptp() + 1e-9)
    ax_psd.fill_betweenx(f_psd[mask_psd], 0, p_norm,
                          color=accent, alpha=0.55)
    ax_psd.plot(p_norm, f_psd[mask_psd], color=accent, lw=0.8)
    ax_psd.set_ylim(FREQMIN, FREQMAX)
    ax_psd.set_xlim(0, 1.05)
    ax_psd.set_facecolor(BG_AX)
    ax_psd.tick_params(labelbottom=False, labelleft=False,
                       length=2, width=0.5, colors="#374151")
    ax_psd.text(0.5, 1.02, "PSD", transform=ax_psd.transAxes,
                fontsize=FS_PSD, color="#374151", ha="center", va="bottom")
    for sp in ax_psd.spines.values(): sp.set_edgecolor("#d1d5db")
    ax_psd.axhspan(FREQMIN, 5, color="#bfdbfe", alpha=0.40)
    ax_psd.axhspan(5,      15, color="#bbf7d0", alpha=0.35)

    # ── Row 3: Ground Truth ───────────────────────────────────────────────
    gt = np.zeros(len(t_wave), dtype=np.float32)
    if gt_onset is not None:
        gt[t_wave >= gt_onset] = 1.0

    ax_gt.fill_between(t_wave, 0, gt, color=COL_GT, alpha=0.28, zorder=3)
    ax_gt.fill_between(t_wave, gt, 1, color="#e5e7eb", alpha=0.80, zorder=2)
    ax_gt.plot(t_wave, gt, color=COL_GT, lw=2.5, zorder=5)

    draw_vertical(ax_gt, gt_onset,   COL_GT,  lw=1.8, ls="--")
    draw_vertical(ax_gt, p_sec,      COL_P,   lw=1.0, ls=":", alpha=0.55)
    if origin_sec is not None and origin_sec != gt_onset:
        draw_vertical(ax_gt, origin_sec, COL_ORIG, lw=1.0, ls="--", alpha=0.35)

    # GT onset label — placed left/right depending on position
    if gt_onset is not None:
        src_tag  = "ISC P-pick" if (p_sec and abs(gt_onset - p_sec) < 0.01) else "USGS origin"
        lbl_side = "right" if gt_onset < xlim[0] + xspan * 0.55 else "left"
        lbl_x    = gt_onset + (xspan*0.012 if lbl_side=="right" else -xspan*0.012)
        ha_gt    = "left" if lbl_side == "right" else "right"
        ax_gt.text(lbl_x, 0.58, f"Onset: {gt_onset:.0f}s\n({src_tag})",
                   color=COL_GT, fontsize=FS_ANNOT, va="center", ha=ha_gt, zorder=7,
                   bbox=dict(facecolor=BG_AX, edgecolor=COL_GT, lw=0.8,
                             boxstyle="round,pad=0.22", alpha=0.88))

    ax_gt.set_ylim(-0.06, 1.18)
    ax_gt.set_yticks([0, 1])
    ax_gt.set_yticklabels(["Noise", "Seismic"], fontsize=FS_TICK,
                           color="#374151", fontweight="bold")
    ax_gt.set_ylabel("Ground\nTruth", fontsize=FS_LABEL, color="#374151", labelpad=4)
    style(ax_gt)

    # ── Row 4: Model prediction ───────────────────────────────────────────
    detected = probs >= 0.5
    ax_p.fill_between(t_c, 0, probs, where=detected,
                      color=COL_DET,  alpha=0.48, zorder=3,
                      label="Detected  (≥ 0.5)")
    ax_p.fill_between(t_c, 0, probs, where=~detected,
                      color=COL_NDET, alpha=0.22, zorder=3,
                      label="Not detected  (< 0.5)")
    ax_p.plot(t_c, probs, color="#111827", lw=1.4, zorder=5,
              label="P(seismic)")
    ax_p.axhline(0.5, color=COL_THOLD, lw=1.2, ls="--", zorder=4,
                 label="Threshold 0.5")

    draw_vertical(ax_p, gt_onset, COL_GT, lw=1.8, ls="--")
    draw_vertical(ax_p, p_sec,    COL_P,  lw=1.0, ls=":", alpha=0.55)

    # Minimum latency — label at top-right of its line
    if gt_onset is not None:
        min_det = gt_onset + WIN_SEC
        if xlim[0] < min_det < xlim[1]:
            ax_p.axvline(min_det, color="#4b5563", lw=1.0, ls=":", zorder=4)
            top_label(ax_p, min_det, f"Min. latency ({WIN_SEC}s)",
                      "#6b7280", y_frac=0.92, side="right", fontsize=FS_BAND)

    # First detection — label below its line, left/right depending on position
    det_idx = np.where(detected)[0]
    if len(det_idx):
        t_first  = t_c[det_idx[0]]
        p_first  = probs[det_idx[0]]
        ax_p.axvline(t_first, color=COL_DET, lw=1.2, ls="--",
                     alpha=0.75, zorder=6)
        fd_side  = "right" if t_first < xlim[0] + xspan * 0.60 else "left"
        fd_x     = t_first + (xspan*0.012 if fd_side=="right" else -xspan*0.012)
        fd_ha    = "left" if fd_side == "right" else "right"
        ax_p.text(fd_x, 0.72,
                  f"1st detection\n{t_first:.0f}s  p={p_first:.2f}",
                  color=COL_DET, fontsize=FS_ANNOT, va="top", ha=fd_ha, zorder=8,
                  bbox=dict(facecolor=BG_AX, edgecolor=COL_DET, lw=0.8,
                            boxstyle="round,pad=0.22", alpha=0.88))

    ax_p.set_ylim(-0.05, 1.10)
    ax_p.set_yticks([0, 0.5, 1.0])
    ax_p.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    ax_p.set_ylabel("P(seismic)\nmodel", fontsize=FS_LABEL,
                    color="#374151", labelpad=4)
    ax_p.set_xlabel(
        "Time (s)   —   p(t) = model decision after processing window [t − 60 s,  t]",
        fontsize=FS_XLABEL, color="#374151")
    ax_p.legend(loc="upper left", fontsize=FS_LEGEND, ncol=4,
                facecolor="#f9fafb", labelcolor="#111827",
                edgecolor="#d1d5db", framealpha=0.95, handlelength=1.4)
    style(ax_p, bottom=True)


# ─── Compose figure ───────────────────────────────────────────────────────────
n_panels = len(cases)
fig = plt.figure(figsize=(22, 9.2 * n_panels), facecolor=BG)
fig.patch.set_facecolor(BG)

outer = gridspec.GridSpec(
    n_panels, 1, figure=fig,
    hspace=0.48,
    left=0.058, right=0.984,
    top=0.894, bottom=0.018,   # headroom for taller title block
)

# ── Solid title background strip ───────────────────────────────────────────
from matplotlib.patches import FancyBboxPatch
title_bg = FancyBboxPatch(
    (0, 0.898), 1, 0.102,
    transform=fig.transFigure, clip_on=False,
    boxstyle="square,pad=0", linewidth=0,
    facecolor="#f0f4f8", zorder=0,
)
fig.add_artist(title_bg)

# Accent strip at the very top
fig.add_artist(plt.matplotlib.lines.Line2D(
    [0.0, 1.0], [1.0, 1.0],
    transform=fig.transFigure, color="#2563eb",
    linewidth=3.5, zorder=3, solid_capstyle="butt",
))

# Divider line between title block and panels
fig.add_artist(plt.matplotlib.lines.Line2D(
    [0.02, 0.98], [0.898, 0.898],
    transform=fig.transFigure, color="#cbd5e0",
    linewidth=1.2, zorder=1,
))

# ── Main title ─────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.993,
    "Seismic Signal CNN model - Ecuador  M ≥ 4.0  (2014–2024)",
    ha="center", va="top",
    fontsize=20, fontweight="bold", color="#111827", zorder=2,
    fontfamily="DejaVu Sans",
)

# ── Subtitle 1 — row labels ─────────────────────────────────────────────────
fig.text(
    0.5, 0.964,
    "Row 1: 3-Component Waveforms "
    "Row 2: STFT Spectrogram "
    "Row 3: Ground Truth (ISC Bulletin P-picks) "
    "Row 4: P seismic ",
    ha="center", va="top",
    fontsize=16, color="#374151", zorder=2,
)

# ── Subtitle 2 — colour legend guide ────────────────────────────────────────
fig.text(
    0.5, 0.933,
    "Amber dashed = USGS origin    Blue solid = ISC P-arrival   "
    "Amber solid = ISC S-arrival   Green dashed = GT onset   "
    "Red = detected   Blue = not detected   "
    "Grey dotted = min. latency (P + 60 s)",
    ha="center", va="top",
    fontsize=12, color="#4b5563", zorder=2,
)

for i, case in enumerate(cases):
    draw_panel(fig, outer[i], case, i)
    print(f"  Panel {i+1}/{n_panels}: {case['label']}")

print("\nSaving figure...")
plt.savefig(OUT_PATH, dpi=160, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"Figure saved: {OUT_PATH}")
