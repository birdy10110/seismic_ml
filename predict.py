"""
predict.py
Classifies MiniSEED files using the trained CNN model.

Usage:
  python predict.py path/to/file.mseed
  python predict.py data/waveforms/signal/20220101_170354/
  python predict.py data/waveforms/signal/20220101_170354/ --threshold 0.7

Output:
  Probability of seismic signal and predicted label for each station.
"""

import os
import sys
import glob
import argparse
import numpy as np
import torch
import torch.nn as nn
from obspy import read
import config

# ─── Architecture (same as 04_train_model.py) ─────────────────────────────────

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


# ─── Preprocessing (same as 03_build_dataset.py) ──────────────────────────────

N_SAMPLES         = int(config.WINDOW_LENGTH_SEC * config.TARGET_SAMPLING_RATE)
PRE_NOISE_SAMPLES = int(10 * config.TARGET_SAMPLING_RATE)


def preprocess_stream(st, is_signal=True):
    """
    Applies the same preprocessing as 03_build_dataset.py.
    Returns list of (station_key, array (3, N_SAMPLES)).
    """
    from typing import Dict, List

    st = st.copy()
    st.merge(method=1, fill_value=0)
    st.detrend("demean")
    st.detrend("linear")
    st.resample(config.TARGET_SAMPLING_RATE)
    st.taper(max_percentage=0.05)
    st.filter("bandpass", freqmin=config.FREQMIN, freqmax=config.FREQMAX, zerophase=True)

    # Group by station
    stations: Dict[str, list] = {}
    for tr in st:
        key = f"{tr.stats.network}.{tr.stats.station}"
        stations.setdefault(key, []).append(tr)

    results = []
    for sta_key, traces in stations.items():
        # Select 3 components
        components_found = []
        for comp_set in [["Z"], ["N", "1"], ["E", "2"]]:
            tr_sel = None
            for c in comp_set:
                matches = [t for t in traces if t.stats.channel[-1] == c]
                if matches:
                    tr_sel = matches[0]
                    break
            if tr_sel is None:
                break
            components_found.append(tr_sel)

        if len(components_found) < 3:
            continue

        waveform = []
        valid = True
        for tr in components_found:
            full_data = tr.data.copy().astype(np.float32)

            # Normalize by RMS of first 10s
            pre_noise = full_data[:PRE_NOISE_SAMPLES]
            noise_rms = np.sqrt(np.mean(pre_noise ** 2)) + 1e-10
            full_data = full_data / noise_rms
            full_data = np.clip(full_data, -50.0, 50.0)

            # Window: signal → [N_SAMPLES:2*N_SAMPLES], noise → [:N_SAMPLES]
            if is_signal:
                start, end = N_SAMPLES, 2 * N_SAMPLES
            else:
                start, end = 0, N_SAMPLES

            if len(full_data) >= end:
                data = full_data[start:end]
            elif len(full_data) > start:
                segment = full_data[start:]
                data = np.pad(segment, (0, N_SAMPLES - len(segment)))
            else:
                valid = False
                break

            waveform.append(data)

        if not valid or len(waveform) < 3:
            continue

        results.append((sta_key, np.array(waveform, dtype=np.float32)))

    return results


# ─── Model loading ────────────────────────────────────────────────────────────

MODEL_PATH = "data/dataset/best_model.pt"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}.\n"
            "Run first: python 04_train_model.py"
        )
    model = SeismicCNN(n_channels=3, n_samples=N_SAMPLES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


def predict_waveforms(model, waveforms):
    """
    waveforms: list of arrays (3, N_SAMPLES)
    Returns list of probabilities [0, 1].
    """
    if not waveforms:
        return []
    X = torch.tensor(np.stack(waveforms), dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = model(X)
        probs  = torch.sigmoid(logits).cpu().numpy()
    return probs.tolist()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Classify seismic signals using the trained CNN model."
    )
    parser.add_argument("path", help=".mseed file or folder containing .mseed files")
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Probability threshold to classify as signal (default: 0.5)"
    )
    parser.add_argument(
        "--signal", action="store_true",
        help="Indicate the stream has 60s pre-origin + post-origin data (extracts post window)"
    )
    args = parser.parse_args()

    path      = args.path
    threshold = args.threshold
    is_signal = args.signal

    # Load files
    if os.path.isdir(path):
        mseed_files = glob.glob(os.path.join(path, "*.mseed"))
        if not mseed_files:
            print(f"No .mseed files found in {path}")
            sys.exit(1)
        print(f"Loading {len(mseed_files)} files from {path}...")
        st = read(mseed_files[0])
        for f in mseed_files[1:]:
            st += read(f)
    elif os.path.isfile(path):
        print(f"Loading {path}...")
        st = read(path)
    else:
        print(f"Path not found: {path}")
        sys.exit(1)

    # Preprocess
    print("Preprocessing...")
    station_waveforms = preprocess_stream(st, is_signal=is_signal)

    if not station_waveforms:
        print("Could not extract stations with all 3 components (Z, N, E).")
        sys.exit(1)

    # Predict
    print(f"Loading model from {MODEL_PATH} ({DEVICE})...")
    model = load_model()

    sta_keys   = [s[0] for s in station_waveforms]
    waveforms  = [s[1] for s in station_waveforms]
    probs      = predict_waveforms(model, waveforms)

    # Display results
    print()
    print("=" * 55)
    print(f"{'Station':<20} {'P(signal)':>10}  {'Prediction'}")
    print("=" * 55)
    for sta, prob in zip(sta_keys, probs):
        label = "SEISMIC SIGNAL" if prob >= threshold else "noise"
        bar   = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
        print(f"{sta:<20} {prob:>9.1%}  [{bar}]  {label}")
    print("=" * 55)

    n_signal = sum(1 for p in probs if p >= threshold)
    print(f"\nSummary: {n_signal}/{len(probs)} stations classified as seismic signal")
    print(f"Threshold used: {threshold}")


if __name__ == "__main__":
    main()
