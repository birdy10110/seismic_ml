"""
03_build_dataset.py
Processes downloaded MiniSEED files and builds an HDF5 dataset for ML.

Per-trace pipeline:
  1. Read MiniSEED  →  3-component Stream (Z, N, E)
  2. Merge + resample to TARGET_SAMPLING_RATE
  3. Detrend → taper → bandpass filter
  4. Extract fixed window of WINDOW_LENGTH_SEC
  5. Compute SNR  →  discard very low quality samples
  6. Normalize by maximum amplitude
  7. Label: 1 = seismic signal, 0 = ambient noise

HDF5 output:
  X  : float32  (N, 3, samples)   — 3 components, WINDOW_LENGTH_SEC seconds
  y  : int8     (N,)              — 0 = noise, 1 = signal
"""

import os
import glob
import numpy as np
import h5py
from typing import Dict, List
import warnings
from obspy import read
from obspy.core.inventory import read_inventory, Inventory
from tqdm import tqdm
import config

# ─── Constants ────────────────────────────────────────────────────────────────
N_SAMPLES      = int(config.WINDOW_LENGTH_SEC * config.TARGET_SAMPLING_RATE)
COMPONENTS     = ["Z", "N", "E", "1", "2"]   # accepted aliases
SNR_MIN_DB     = 3.0    # samples with SNR < 3 dB are discarded (very doubtful signal)
SNR_NOISE_MAX  = 10.0   # lowered 15→10 dB: stricter to exclude earthquakes in noise
AUG_PER_SAMPLE = 2      # augmented copies per signal sample
FLAT_AMP_MIN   = 0.01   # traces with mean amplitude < threshold discarded (gaps / instrument failure)
ZERO_FRAC_MAX  = 0.05   # traces with > 5% zeros are discarded

# ─── Spectral criteria tectonic vs volcanic (Chouet & Matoza 2013) ─────────
# LP events / volcanic tremor: dominant energy in 1–5 Hz (>60% of total 1–20 Hz)
# Tectonic earthquake:          broadband energy, >20% in 5–15 Hz
LP_RATIO_MAX      = 0.60   # noise with >60% energy in 1–5 Hz → LP/tremor → discard
TECTONIC_HF_MIN   = 0.20   # signal with <20% energy in 5–15 Hz → likely LP → discard

# ─── StationXML inventory (instrumental response) ────────────────────────────
# Loads all StationXML files at once for response removal.
# If REMOVE_RESPONSE=False or no files, INVENTORY stays None (no correction).
INVENTORY: Inventory | None = None
if config.REMOVE_RESPONSE:
    xml_files = glob.glob(os.path.join(config.STATIONXML_DIR, "*.xml"))
    if xml_files:
        print(f"Loading instrumental response inventory ({len(xml_files)} StationXML files)...")
        inv = read_inventory(xml_files[0])
        for xf in xml_files[1:]:
            try:
                inv += read_inventory(xf)
            except Exception:
                pass
        INVENTORY = inv
        print(f"  Inventory loaded: {len(inv.networks)} networks, {sum(len(n) for n in inv)} stations")
    else:
        print(f"WARNING: REMOVE_RESPONSE=True but no files found in {config.STATIONXML_DIR}")


# ─── Functions ────────────────────────────────────────────────────────────────

def augment_waveform(
    wf: np.ndarray,
    rng: np.random.Generator,
    n_augments: int = AUG_PER_SAMPLE,
) -> List[np.ndarray]:
    """
    Generates augmented versions of a waveform (3, N_SAMPLES):
      - Random circular time shift ±500 samples
      - Additive Gaussian noise: 1–5% of maximum amplitude
    Each augmented version is re-normalized per component.
    """
    augmented = []
    for _ in range(n_augments):
        aug = wf.copy()
        # Random circular time shift
        shift = int(rng.integers(-500, 501))
        aug = np.roll(aug, shift, axis=1)
        # Additive Gaussian noise
        noise_level = float(rng.uniform(0.01, 0.05))
        aug += rng.standard_normal(aug.shape).astype(np.float32) * noise_level
        # Re-normalize per component
        for i in range(aug.shape[0]):
            max_amp = np.abs(aug[i]).max()
            if max_amp > 0:
                aug[i] /= max_amp
        augmented.append(aug)
    return augmented


def _spectral_bands(wf: np.ndarray):
    """
    Computes spectral energy fractions per band using FFT (fast).
    Returns (lp_ratio_mean, hf_ratio_mean) averaged over 3 components.

    Chouet & Matoza (2013) criterion:
      - Volcanic LP/tremor: >60% energy in 1–5 Hz
      - Tectonic:           >20% energy in 5–15 Hz
    FFT is ~10× faster than Welch for 6000-sample windows.
    """
    sr    = config.TARGET_SAMPLING_RATE
    n     = wf.shape[1]
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    lp_ratios, hf_ratios = [], []
    for i in range(wf.shape[0]):
        power = np.abs(np.fft.rfft(wf[i])) ** 2
        total = power[(freqs >= 1) & (freqs <= 20)].sum()
        lp    = power[(freqs >= 1) & (freqs <=  5)].sum()
        hf    = power[(freqs >= 5) & (freqs <= 15)].sum()
        lp_ratios.append(lp / total if total > 1e-30 else 0.0)
        hf_ratios.append(hf / total if total > 1e-30 else 0.0)
    return float(np.mean(lp_ratios)), float(np.mean(hf_ratios))


def lp_ratio(wf: np.ndarray) -> float:
    return _spectral_bands(wf)[0]


def hf_ratio(wf: np.ndarray) -> float:
    return _spectral_bands(wf)[1]


def compute_snr_db(data: np.ndarray) -> float:
    """
    SNR: compares second half (P+S+coda) with first half (pre-P onset).
    With the window fix, data is already [0s, +60s] post-origin:
      - first half: [0s, +30s]  → pre-arrival or incipient P
      - second half: [+30s, +60s] → S + coda, higher amplitude in real earthquakes
    """
    half = len(data) // 2
    noise_rms  = np.sqrt(np.mean(data[:half]  ** 2)) + 1e-12
    signal_rms = np.sqrt(np.mean(data[half:]  ** 2)) + 1e-12
    return 20.0 * np.log10(signal_rms / noise_rms)


def compute_snr_3c(wf: np.ndarray):
    """
    Computes SNR on all 3 components (Z, N/1, E/2).
    Returns (snr_mean, snr_max).
    - snr_mean: average quality → seismic signal filter
    - snr_max : maximum on any component → contaminated noise filter
    """
    snrs = [compute_snr_db(wf[i]) for i in range(wf.shape[0])]
    return float(np.mean(snrs)), float(np.max(snrs))


def process_event_folder(folder: str, is_signal: bool = False):
    """
    Reads all MiniSEED files from a folder (one event / one noise window),
    groups by station and returns a list of (3, N_SAMPLES) arrays.

    is_signal=True  → extracts window [N_SAMPLES:2*N_SAMPLES] (0s to +60s post-origin)
    is_signal=False → extracts window [:N_SAMPLES] (first 60s of noise stream)

    Normalization: scales by RMS of the first 10s of the stream (pre-event noise floor).
    This preserves relative signal/noise amplitude information, unlike
    normalizing by the maximum (which destroys that contrast).
    """
    PRE_NOISE_SAMPLES = int(10 * config.TARGET_SAMPLING_RATE)  # 10s = 1000 samples

    mseed_files = glob.glob(os.path.join(folder, "*.mseed"))
    if not mseed_files:
        return []

    # Group files by station (NET.STA)
    stations: Dict[str, List[str]] = {}
    for f in mseed_files:
        base = os.path.basename(f)
        parts = base.split(".")
        if len(parts) >= 2:
            key = f"{parts[0]}.{parts[1]}"
            stations.setdefault(key, []).append(f)

    results = []
    for sta_key, files in stations.items():
        try:
            st = read(files[0])
            for f in files[1:]:
                st += read(f)

            st.merge(method=1, fill_value=0)
            st.detrend("demean")
            st.detrend("linear")
            st.resample(config.TARGET_SAMPLING_RATE)
            st.taper(max_percentage=0.05)

            # Instrumental response removal (improvement #1)
            # Converts counts → m/s (VEL). Done before bandpass filter.
            # pre_filt applies cosine taper in frequency to avoid amplifying noise
            # outside the band (especially below 1 Hz and above 40 Hz).
            # If the channel has no response in the inventory, the station is discarded
            # to avoid mixing corrected and uncorrected data.
            if INVENTORY is not None:
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message = ".*ensitivit.*differ",
                        )
                        st.remove_response(
                            inventory  = INVENTORY,
                            output     = config.RESPONSE_OUTPUT,
                            pre_filt   = config.RESPONSE_PRE_FILT,
                            water_level= 60,
                        )
                except Exception:
                    # No response metadata → discard this station
                    discarded["no_response"] += 1
                    continue

            st.filter(
                "bandpass",
                freqmin   = config.FREQMIN,
                freqmax   = config.FREQMAX,
                zerophase = True,
            )

            # Select 3 components: Z first, then N/1, E/2
            components_found = []
            for comp_set in [["Z"], ["N", "1"], ["E", "2"]]:
                tr = None
                for c in comp_set:
                    sel = st.select(component=c)
                    if sel:
                        tr = sel[0]
                        break
                if tr is None:
                    break
                components_found.append(tr)

            if len(components_found) < 3:
                continue  # need all 3 components

            waveform = []
            valid = True
            for tr in components_found:
                full_data = tr.data.copy().astype(np.float32)

                # Normalize by RMS of first 10s (pre-event noise)
                # Preserves signal/noise amplitude contrast
                pre_noise = full_data[:PRE_NOISE_SAMPLES]
                noise_rms = np.sqrt(np.mean(pre_noise ** 2)) + 1e-10
                full_data = full_data / noise_rms
                # Clip extreme values (very close / very strong earthquakes)
                full_data = np.clip(full_data, -50.0, 50.0)

                # Extract window by type:
                # signal → [N_SAMPLES : 2*N_SAMPLES] = [0s, +60s] post-origin
                # noise  → [:N_SAMPLES]               = first 60s of stream
                if is_signal:
                    start = N_SAMPLES
                    end   = 2 * N_SAMPLES
                else:
                    start = 0
                    end   = N_SAMPLES

                if len(full_data) >= end:
                    data = full_data[start:end]
                elif len(full_data) > start:
                    # Stream shorter than expected: pad with zeros
                    segment = full_data[start:]
                    data = np.pad(segment, (0, N_SAMPLES - len(segment)))
                else:
                    valid = False
                    break

                waveform.append(data)

            if not valid:
                continue

            results.append(np.array(waveform, dtype=np.float32))  # (3, N_SAMPLES)

        except Exception:
            continue

    return results


# ─── Paths ────────────────────────────────────────────────────────────────────
SIGNAL_BASE = os.path.join(config.WAVEFORM_DIR, "signal")
NOISE_BASE  = os.path.join(config.WAVEFORM_DIR, "noise")

signal_folders = sorted(glob.glob(os.path.join(SIGNAL_BASE, "*")))
noise_folders  = sorted(glob.glob(os.path.join(NOISE_BASE,  "*")))

if not signal_folders and not noise_folders:
    raise RuntimeError(
        "No waveform folders found.\n"
        "Run first: python 02_download_waveforms.py"
    )

print(f"Signal folders : {len(signal_folders)}")
print(f"Noise folders  : {len(noise_folders)}")

# ─── Process signal ───────────────────────────────────────────────────────────
discarded = {
    "signal_low_snr":  0,
    "noise_high_snr":  0,
    "flat_traces":     0,
    "no_response":     0,
    "signal_lp_volc":  0,   # signal discarded for volcanic LP (insufficient broadband)
    "noise_lp_volc":   0,   # noise discarded for LP/volcanic tremor
}

print("\nProcessing seismic signal...")
# signal_events: list of events; each element is a list of valid waveforms for that event.
# Grouping by event is critical to avoid data leakage between stations of the same earthquake.
signal_events: List[List[np.ndarray]] = []
for folder in tqdm(signal_folders, unit="event"):
    waveforms = process_event_folder(folder, is_signal=True)
    valid_wfs = []
    for wf in waveforms:
        # Discard flat or gapped traces
        if np.mean(np.abs(wf)) < FLAT_AMP_MIN or np.mean(wf == 0) > ZERO_FRAC_MAX:
            discarded["flat_traces"] += 1
            continue
        # Minimum required SNR
        snr_mean, _ = compute_snr_3c(wf)
        if snr_mean < SNR_MIN_DB:
            discarded["signal_low_snr"] += 1
            continue
        # Tectonic spectral filter (Chouet & Matoza 2013):
        # signal with <20% energy in 5–15 Hz → likely volcanic LP → discard
        if hf_ratio(wf) < TECTONIC_HF_MIN:
            discarded["signal_lp_volc"] += 1
            continue
        valid_wfs.append(wf)
    if valid_wfs:
        signal_events.append(valid_wfs)

n_signal_wfs = sum(len(e) for e in signal_events)
print(f"  Valid signal events: {len(signal_events)}  ({n_signal_wfs} waveforms)")

# ─── Process noise ────────────────────────────────────────────────────────────
print("Processing ambient noise...")
noise_events: List[List[np.ndarray]] = []
for folder in tqdm(noise_folders, unit="window"):
    waveforms = process_event_folder(folder, is_signal=False)
    valid_wfs = []
    for wf in waveforms:
        # Discard flat or gapped traces
        if np.mean(np.abs(wf)) < FLAT_AMP_MIN or np.mean(wf == 0) > ZERO_FRAC_MAX:
            discarded["flat_traces"] += 1
            continue
        # Maximum SNR: if ANY component has high SNR → earthquake present
        _, snr_max = compute_snr_3c(wf)
        if snr_max > SNR_NOISE_MAX:
            discarded["noise_high_snr"] += 1
            continue
        # Spectral LP/volcanic tremor filter (Chouet & Matoza 2013):
        # noise with >60% energy in 1–5 Hz → LP event or tremor → discard
        if lp_ratio(wf) > LP_RATIO_MAX:
            discarded["noise_lp_volc"] += 1
            continue
        valid_wfs.append(wf)
    if valid_wfs:
        noise_events.append(valid_wfs)

n_noise_wfs = sum(len(e) for e in noise_events)
print(f"  Valid noise windows: {len(noise_events)}  ({n_noise_wfs} waveforms)")

# ─── Split by event BEFORE augmentation (prevents data leakage) ───────────────
# Split over EVENTS (folders), not individual waveforms.
# All stations from the same earthquake stay in the same fold.
rng_split = np.random.default_rng(42)

def event_split(n, train_frac=0.70, val_frac=0.15):
    """Event indices for train/val/test without overlap."""
    idx     = rng_split.permutation(n)
    n_train = int(train_frac * n)
    n_val   = int(val_frac   * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

def count_wfs(events, indices):
    return sum(len(events[i]) for i in indices)

sig_train_ev, sig_val_ev, sig_test_ev = event_split(len(signal_events))
noi_train_ev, noi_val_ev, noi_test_ev = event_split(len(noise_events))

print(f"\n  Signal — Train: {len(sig_train_ev)} ev ({count_wfs(signal_events, sig_train_ev)} wf)"
      f"  Val: {len(sig_val_ev)} ev ({count_wfs(signal_events, sig_val_ev)} wf)"
      f"  Test: {len(sig_test_ev)} ev ({count_wfs(signal_events, sig_test_ev)} wf)")
print(f"  Noise  — Train: {len(noi_train_ev)} ev ({count_wfs(noise_events, noi_train_ev)} wf)"
      f"  Val: {len(noi_val_ev)} ev ({count_wfs(noise_events, noi_val_ev)} wf)"
      f"  Test: {len(noi_test_ev)} ev ({count_wfs(noise_events, noi_test_ev)} wf)")

# ─── Build all_X / all_y / all_split ──────────────────────────────────────────
# split: 0 = train | 1 = val | 2 = test
all_X, all_y, all_split = [], [], []
rng_aug = np.random.default_rng(42)

# Train — signal with augmentation
train_sig_X = []
for i in sig_train_ev:
    for wf in signal_events[i]:
        train_sig_X.append(wf)
        for aug_wf in augment_waveform(wf, rng_aug, AUG_PER_SAMPLE):
            train_sig_X.append(aug_wf)

train_noi_X = []
for i in noi_train_ev:
    for wf in noise_events[i]:
        train_noi_X.append(wf)
        for aug_wf in augment_waveform(wf, rng_aug, AUG_PER_SAMPLE):   # improvement #8
            train_noi_X.append(aug_wf)

# Balance train (subsample majority class)
n_train_keep = min(len(train_sig_X), len(train_noi_X))
rng_bal      = np.random.default_rng(42)
sel_sig = rng_bal.choice(len(train_sig_X), size=n_train_keep, replace=False)
sel_noi = rng_bal.choice(len(train_noi_X), size=n_train_keep, replace=False)
for i in sel_sig:
    all_X.append(train_sig_X[i]); all_y.append(1); all_split.append(0)
for i in sel_noi:
    all_X.append(train_noi_X[i]); all_y.append(0); all_split.append(0)

# Val — originals only, no augmentation
for i in sig_val_ev:
    for wf in signal_events[i]:
        all_X.append(wf); all_y.append(1); all_split.append(1)
for i in noi_val_ev:
    for wf in noise_events[i]:
        all_X.append(wf); all_y.append(0); all_split.append(1)

# Test — originals only, no augmentation
for i in sig_test_ev:
    for wf in signal_events[i]:
        all_X.append(wf); all_y.append(1); all_split.append(2)
for i in noi_test_ev:
    for wf in noise_events[i]:
        all_X.append(wf); all_y.append(0); all_split.append(2)

n_val_sig  = count_wfs(signal_events, sig_val_ev)
n_val_noi  = count_wfs(noise_events,  noi_val_ev)
n_test_sig = count_wfs(signal_events, sig_test_ev)
n_test_noi = count_wfs(noise_events,  noi_test_ev)
print(f"\n  Train: {n_train_keep} signal + {n_train_keep} noise = {2*n_train_keep}")
print(f"  Val  : {n_val_sig} signal + {n_val_noi} noise")
print(f"  Test : {n_test_sig} signal + {n_test_noi} noise")

# ─── Save HDF5 ────────────────────────────────────────────────────────────────
if not all_X:
    raise RuntimeError("Empty dataset. Check downloaded waveforms.")

X         = np.array(all_X,    dtype=np.float32)   # (N, 3, samples)
y         = np.array(all_y,    dtype=np.int8)       # (N,)
split_arr = np.array(all_split, dtype=np.int8)      # (N,) 0=train 1=val 2=test

os.makedirs(os.path.dirname(config.DATASET_PATH), exist_ok=True)

with h5py.File(config.DATASET_PATH, "w") as f:
    f.create_dataset("X",     data=X,         compression="gzip", compression_opts=4)
    f.create_dataset("y",     data=y,         compression="gzip")
    f.create_dataset("split", data=split_arr, compression="gzip")

    f.attrs["description"]       = "Ecuador seismic signal vs noise — 2022-2024 M>=2.5"
    f.attrs["n_signal"]          = int((y == 1).sum())
    f.attrs["n_noise"]           = int((y == 0).sum())
    f.attrs["sampling_rate_hz"]  = config.TARGET_SAMPLING_RATE
    f.attrs["window_length_sec"] = config.WINDOW_LENGTH_SEC
    f.attrs["freqmin_hz"]        = config.FREQMIN
    f.attrs["freqmax_hz"]        = config.FREQMAX
    f.attrs["n_samples"]         = N_SAMPLES
    f.attrs["aug_per_sample"]    = AUG_PER_SAMPLE
    f.attrs["response_removed"]  = config.REMOVE_RESPONSE
    f.attrs["response_output"]   = config.RESPONSE_OUTPUT if config.REMOVE_RESPONSE else "none"

print("\n" + "=" * 60)
print("Dataset created successfully")
print(f"  Total samples      : {len(y)}")
print(f"  Seismic signal     : {(y == 1).sum()}")
print(f"  Ambient noise      : {(y == 0).sum()}")
print(f"  Shape X            : {X.shape}   (samples, components, points)")
resp_status = f"enabled (output={config.RESPONSE_OUTPUT})" if config.REMOVE_RESPONSE else "disabled"
print(f"\n  Response removal               : {resp_status}")
print(f"  SNR computed on                : 3 components (signal mean / noise max)")
print(f"  Augmentation                   : signal + noise ({AUG_PER_SAMPLE} copies/sample in train)")
print(f"  Discarded — no response in inv        : {discarded['no_response']}")
print(f"  Discarded — signal low SNR (<{SNR_MIN_DB}dB)      : {discarded['signal_low_snr']}")
print(f"  Discarded — signal volcanic LP (<{TECTONIC_HF_MIN:.0%} HF): {discarded['signal_lp_volc']}")
print(f"  Discarded — noise high SNR (>{SNR_NOISE_MAX}dB)      : {discarded['noise_high_snr']}")
print(f"  Discarded — noise LP/volcanic tremor  : {discarded['noise_lp_volc']}")
print(f"  Discarded — flat traces               : {discarded['flat_traces']}")
print(f"\nDataset saved to: {config.DATASET_PATH}")
