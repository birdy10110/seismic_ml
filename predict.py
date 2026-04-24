"""
predict.py
Clasifica archivos MiniSEED usando el modelo CNN entrenado.

Uso:
  python predict.py ruta/al/archivo.mseed
  python predict.py data/waveforms/signal/20220101_170354/
  python predict.py data/waveforms/signal/20220101_170354/ --threshold 0.7

Salida:
  Probabilidad de señal sísmica y etiqueta predicha para cada estación.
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

# ─── Arquitectura (igual que 04_train_model.py) ───────────────────────────────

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


# ─── Preprocesamiento (igual que 03_build_dataset.py) ─────────────────────────

N_SAMPLES         = int(config.WINDOW_LENGTH_SEC * config.TARGET_SAMPLING_RATE)
PRE_NOISE_SAMPLES = int(10 * config.TARGET_SAMPLING_RATE)


def preprocess_stream(st, is_signal=True):
    """
    Aplica el mismo preprocesamiento que 03_build_dataset.py.
    Devuelve lista de (station_key, array (3, N_SAMPLES)).
    """
    from typing import Dict, List

    st = st.copy()
    st.merge(method=1, fill_value=0)
    st.detrend("demean")
    st.detrend("linear")
    st.resample(config.TARGET_SAMPLING_RATE)
    st.taper(max_percentage=0.05)
    st.filter("bandpass", freqmin=config.FREQMIN, freqmax=config.FREQMAX, zerophase=True)

    # Agrupar por estación
    stations: Dict[str, list] = {}
    for tr in st:
        key = f"{tr.stats.network}.{tr.stats.station}"
        stations.setdefault(key, []).append(tr)

    results = []
    for sta_key, traces in stations.items():
        # Seleccionar 3 componentes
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

            # Normalizar por RMS primeros 10s
            pre_noise = full_data[:PRE_NOISE_SAMPLES]
            noise_rms = np.sqrt(np.mean(pre_noise ** 2)) + 1e-10
            full_data = full_data / noise_rms
            full_data = np.clip(full_data, -50.0, 50.0)

            # Ventana: si es señal tomar [N_SAMPLES:2*N_SAMPLES], si es ruido [:N_SAMPLES]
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


# ─── Carga del modelo ─────────────────────────────────────────────────────────

MODEL_PATH = "data/dataset/best_model.pt"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Modelo no encontrado en {MODEL_PATH}.\n"
            "Ejecuta primero: python 04_train_model.py"
        )
    model = SeismicCNN(n_channels=3, n_samples=N_SAMPLES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


def predict_waveforms(model, waveforms):
    """
    waveforms: lista de arrays (3, N_SAMPLES)
    Devuelve lista de probabilidades [0, 1].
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
        description="Clasifica señales sísmicas usando el modelo CNN entrenado."
    )
    parser.add_argument("ruta", help="Archivo .mseed o carpeta con archivos .mseed")
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Umbral de probabilidad para clasificar como señal (default: 0.5)"
    )
    parser.add_argument(
        "--signal", action="store_true",
        help="Indicar que el stream tiene 60s pre-origen + datos post-origen (extrae ventana post)"
    )
    args = parser.parse_args()

    ruta      = args.ruta
    threshold = args.threshold
    is_signal = args.signal

    # Cargar archivos
    if os.path.isdir(ruta):
        mseed_files = glob.glob(os.path.join(ruta, "*.mseed"))
        if not mseed_files:
            print(f"No se encontraron archivos .mseed en {ruta}")
            sys.exit(1)
        print(f"Cargando {len(mseed_files)} archivos de {ruta}...")
        st = read(mseed_files[0])
        for f in mseed_files[1:]:
            st += read(f)
    elif os.path.isfile(ruta):
        print(f"Cargando {ruta}...")
        st = read(ruta)
    else:
        print(f"Ruta no encontrada: {ruta}")
        sys.exit(1)

    # Preprocesar
    print("Preprocesando...")
    station_waveforms = preprocess_stream(st, is_signal=is_signal)

    if not station_waveforms:
        print("No se pudieron extraer estaciones con las 3 componentes (Z, N, E).")
        sys.exit(1)

    # Predecir
    print(f"Cargando modelo desde {MODEL_PATH} ({DEVICE})...")
    model = load_model()

    sta_keys   = [s[0] for s in station_waveforms]
    waveforms  = [s[1] for s in station_waveforms]
    probs      = predict_waveforms(model, waveforms)

    # Mostrar resultados
    print()
    print("=" * 55)
    print(f"{'Estación':<20} {'P(señal)':>10}  {'Predicción'}")
    print("=" * 55)
    for sta, prob in zip(sta_keys, probs):
        etiqueta = "SEÑAL SISMICA" if prob >= threshold else "ruido"
        barra    = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
        print(f"{sta:<20} {prob:>9.1%}  [{barra}]  {etiqueta}")
    print("=" * 55)

    n_signal = sum(1 for p in probs if p >= threshold)
    print(f"\nResumen: {n_signal}/{len(probs)} estaciones clasificadas como señal sísmica")
    print(f"Threshold usado: {threshold}")


if __name__ == "__main__":
    main()
