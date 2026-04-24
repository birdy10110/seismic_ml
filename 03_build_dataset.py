"""
03_build_dataset.py
Procesa los MiniSEED descargados y construye un dataset HDF5 para ML.

Pipeline por traza:
  1. Leer MiniSEED  →  Stream 3 componentes (Z, N, E)
  2. Merge + resample a TARGET_SAMPLING_RATE
  3. Detrend → taper → bandpass filter
  4. Extraer ventana fija de WINDOW_LENGTH_SEC
  5. Calcular SNR  →  descartar muestras de muy baja calidad
  6. Normalizar por amplitud máxima
  7. Etiquetar: 1 = señal sísmica, 0 = ruido

Salida HDF5:
  X  : float32  (N, 3, samples)   — 3 componentes, WINDOW_LENGTH_SEC segundos
  y  : int8     (N,)              — 0 = ruido, 1 = señal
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

# ─── Constantes ───────────────────────────────────────────────────────────────
N_SAMPLES      = int(config.WINDOW_LENGTH_SEC * config.TARGET_SAMPLING_RATE)
COMPONENTS     = ["Z", "N", "E", "1", "2"]   # aliases aceptados
SNR_MIN_DB     = 3.0    # muestras con SNR < 3 dB se descartan (señal muy dudosa)
SNR_NOISE_MAX  = 10.0   # bajado 15→10 dB: más estricto para excluir sismos en ruido
AUG_PER_SAMPLE = 2      # copias aumentadas por muestra de señal
FLAT_AMP_MIN   = 0.01   # trazas con amplitud media < umbral se descartan (gaps / falla instrumental)
ZERO_FRAC_MAX  = 0.05   # trazas con > 5 % de ceros se descartan

# ─── Criterios espectrales tectónico vs volcánico (Chouet & Matoza 2013) ──────
# LP events / tremor volcánico: energía dominante en 1–5 Hz (>60 % del total 1–20 Hz)
# Sismo tectónico:              energía broadband, >20 % en 5–15 Hz
LP_RATIO_MAX      = 0.60   # ruido con >60 % energía en 1–5 Hz → LP/tremor → descartar
TECTONIC_HF_MIN   = 0.20   # señal con <20 % energía en 5–15 Hz → probable LP → descartar

# ─── Inventario StationXML (respuesta instrumental) ───────────────────────────
# Carga todos los archivos StationXML de una sola vez para remoción de respuesta.
# Si REMOVE_RESPONSE=False o no hay archivos, INVENTORY queda en None (sin corrección).
INVENTORY: Inventory | None = None
if config.REMOVE_RESPONSE:
    xml_files = glob.glob(os.path.join(config.STATIONXML_DIR, "*.xml"))
    if xml_files:
        print(f"Cargando inventario de respuesta instrumental ({len(xml_files)} archivos StationXML)...")
        inv = read_inventory(xml_files[0])
        for xf in xml_files[1:]:
            try:
                inv += read_inventory(xf)
            except Exception:
                pass
        INVENTORY = inv
        print(f"  Inventario cargado: {len(inv.networks)} redes, {sum(len(n) for n in inv)} estaciones")
    else:
        print(f"ADVERTENCIA: REMOVE_RESPONSE=True pero no se encontraron archivos en {config.STATIONXML_DIR}")


# ─── Funciones ────────────────────────────────────────────────────────────────

def augment_waveform(
    wf: np.ndarray,
    rng: np.random.Generator,
    n_augments: int = AUG_PER_SAMPLE,
) -> List[np.ndarray]:
    """
    Genera versiones aumentadas de un waveform (3, N_SAMPLES):
      - Shift temporal aleatorio ±500 muestras (circular)
      - Ruido gaussiano aditivo: 1–5 % de la amplitud máxima
    Cada versión aumentada se re-normaliza por componente.
    """
    augmented = []
    for _ in range(n_augments):
        aug = wf.copy()
        # Desplazamiento temporal circular aleatorio
        shift = int(rng.integers(-500, 501))
        aug = np.roll(aug, shift, axis=1)
        # Ruido gaussiano aditivo
        noise_level = float(rng.uniform(0.01, 0.05))
        aug += rng.standard_normal(aug.shape).astype(np.float32) * noise_level
        # Re-normalizar por componente
        for i in range(aug.shape[0]):
            max_amp = np.abs(aug[i]).max()
            if max_amp > 0:
                aug[i] /= max_amp
        augmented.append(aug)
    return augmented


def _spectral_bands(wf: np.ndarray):
    """
    Calcula las fracciones de energía espectral por banda usando FFT (rápido).
    Retorna (lp_ratio_mean, hf_ratio_mean) promediadas en las 3 componentes.

    Criterio Chouet & Matoza (2013):
      - LP/tremor volcánico: >60 % de energía en 1–5 Hz
      - Tectónico:           >20 % de energía en 5–15 Hz
    FFT es ~10× más rápido que welch para ventanas de 6000 muestras.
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
    SNR: compara segunda mitad (P+S+coda) con primera mitad (pre-P onset).
    Con la corrección de ventana, data es ya [0s, +60s] post-origen:
      - primera mitad: [0s, +30s]  → pre-arribo o P incipiente
      - segunda mitad: [+30s, +60s] → S + coda, mayor amplitud en sismos reales
    """
    half = len(data) // 2
    noise_rms  = np.sqrt(np.mean(data[:half]  ** 2)) + 1e-12
    signal_rms = np.sqrt(np.mean(data[half:]  ** 2)) + 1e-12
    return 20.0 * np.log10(signal_rms / noise_rms)


def compute_snr_3c(wf: np.ndarray):
    """
    Calcula SNR en las 3 componentes (Z, N/1, E/2).
    Devuelve (snr_mean, snr_max).
    - snr_mean: calidad promedio → filtro de señal sísmica
    - snr_max : máximo en cualquier componente → filtro de ruido contaminado
    """
    snrs = [compute_snr_db(wf[i]) for i in range(wf.shape[0])]
    return float(np.mean(snrs)), float(np.max(snrs))


def process_event_folder(folder: str, is_signal: bool = False):
    """
    Lee todos los MiniSEED de una carpeta (un evento / una ventana de ruido),
    agrupa por estación y devuelve lista de arrays (3, N_SAMPLES).

    is_signal=True  → extrae ventana [N_SAMPLES:2*N_SAMPLES] (0s a +60s post-origen)
    is_signal=False → extrae ventana [:N_SAMPLES] (primeros 60s del stream de ruido)

    Normalización: escala por RMS de los primeros 10s del stream (ruido pre-evento).
    Esto preserva la información de amplitud relativa señal/ruido, a diferencia
    de normalizar por el máximo (que destruye ese contraste).
    """
    PRE_NOISE_SAMPLES = int(10 * config.TARGET_SAMPLING_RATE)  # 10s = 1000 muestras

    mseed_files = glob.glob(os.path.join(folder, "*.mseed"))
    if not mseed_files:
        return []

    # Agrupar archivos por estación (NET.STA)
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

            # Remoción de respuesta instrumental (mejora #1)
            # Convierte counts → m/s (VEL). Se hace antes del filtro pasa-banda.
            # pre_filt aplica taper coseno en frecuencia para evitar amplificar ruido
            # fuera de banda (especialmente por debajo de 1 Hz y sobre 40 Hz).
            # Si el canal no tiene respuesta en el inventario, se descarta la estación
            # para no mezclar datos corregidos con no corregidos.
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
                    # Sin metadatos de respuesta → descartar esta estación
                    discarded["no_response"] += 1
                    continue

            st.filter(
                "bandpass",
                freqmin   = config.FREQMIN,
                freqmax   = config.FREQMAX,
                zerophase = True,
            )

            # Seleccionar 3 componentes: Z primero, luego N/1, E/2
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
                continue  # necesitamos las 3 componentes

            waveform = []
            valid = True
            for tr in components_found:
                full_data = tr.data.copy().astype(np.float32)

                # Normalización por RMS de los primeros 10s (ruido pre-evento)
                # Preserva el contraste de amplitud entre señal y ruido
                pre_noise = full_data[:PRE_NOISE_SAMPLES]
                noise_rms = np.sqrt(np.mean(pre_noise ** 2)) + 1e-10
                full_data = full_data / noise_rms
                # Acotar valores extremos (sismos muy cercanos / muy fuertes)
                full_data = np.clip(full_data, -50.0, 50.0)

                # Extraer ventana según tipo:
                # señal  → [N_SAMPLES : 2*N_SAMPLES] = [0s, +60s] post-origen
                # ruido  → [:N_SAMPLES]               = primeros 60s del stream
                if is_signal:
                    start = N_SAMPLES
                    end   = 2 * N_SAMPLES
                else:
                    start = 0
                    end   = N_SAMPLES

                if len(full_data) >= end:
                    data = full_data[start:end]
                elif len(full_data) > start:
                    # Stream más corto de lo esperado: rellenar con ceros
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


# ─── Rutas ────────────────────────────────────────────────────────────────────
SIGNAL_BASE = os.path.join(config.WAVEFORM_DIR, "signal")
NOISE_BASE  = os.path.join(config.WAVEFORM_DIR, "noise")

signal_folders = sorted(glob.glob(os.path.join(SIGNAL_BASE, "*")))
noise_folders  = sorted(glob.glob(os.path.join(NOISE_BASE,  "*")))

if not signal_folders and not noise_folders:
    raise RuntimeError(
        "No se encontraron carpetas de waveforms.\n"
        "Ejecuta primero: python 02_download_waveforms.py"
    )

print(f"Carpetas señal : {len(signal_folders)}")
print(f"Carpetas ruido : {len(noise_folders)}")

# ─── Procesar señal ───────────────────────────────────────────────────────────
discarded = {
    "signal_low_snr":  0,
    "noise_high_snr":  0,
    "flat_traces":     0,
    "no_response":     0,
    "signal_lp_volc":  0,   # señal descartada por LP volcánico (broadband insuficiente)
    "noise_lp_volc":   0,   # ruido descartado por LP/tremor volcánico
}

print("\nProcesando señal sísmica...")
# signal_events: lista de eventos; cada elemento es lista de waveforms válidos de ese evento.
# Agrupar por evento es crítico para evitar data leakage entre estaciones del mismo sismo.
signal_events: List[List[np.ndarray]] = []
for folder in tqdm(signal_folders, unit="evento"):
    waveforms = process_event_folder(folder, is_signal=True)
    valid_wfs = []
    for wf in waveforms:
        # Descartar trazas vacías o con gaps
        if np.mean(np.abs(wf)) < FLAT_AMP_MIN or np.mean(wf == 0) > ZERO_FRAC_MAX:
            discarded["flat_traces"] += 1
            continue
        # SNR mínimo requerido
        snr_mean, _ = compute_snr_3c(wf)
        if snr_mean < SNR_MIN_DB:
            discarded["signal_low_snr"] += 1
            continue
        # Filtro espectral tectónico (Chouet & Matoza 2013):
        # señal con <20 % energía en 5–15 Hz → probable LP volcánico → descartar
        if hf_ratio(wf) < TECTONIC_HF_MIN:
            discarded["signal_lp_volc"] += 1
            continue
        valid_wfs.append(wf)
    if valid_wfs:
        signal_events.append(valid_wfs)

n_signal_wfs = sum(len(e) for e in signal_events)
print(f"  Eventos con señal válida: {len(signal_events)}  ({n_signal_wfs} waveforms)")

# ─── Procesar ruido ───────────────────────────────────────────────────────────
print("Procesando ruido ambiental...")
noise_events: List[List[np.ndarray]] = []
for folder in tqdm(noise_folders, unit="ventana"):
    waveforms = process_event_folder(folder, is_signal=False)
    valid_wfs = []
    for wf in waveforms:
        # Descartar trazas vacías o con gaps
        if np.mean(np.abs(wf)) < FLAT_AMP_MIN or np.mean(wf == 0) > ZERO_FRAC_MAX:
            discarded["flat_traces"] += 1
            continue
        # SNR máximo: si CUALQUIER componente tiene SNR alto → sismo presente
        _, snr_max = compute_snr_3c(wf)
        if snr_max > SNR_NOISE_MAX:
            discarded["noise_high_snr"] += 1
            continue
        # Filtro espectral LP/tremor volcánico (Chouet & Matoza 2013):
        # ruido con >60 % energía en 1–5 Hz → LP event o tremor → descartar
        if lp_ratio(wf) > LP_RATIO_MAX:
            discarded["noise_lp_volc"] += 1
            continue
        valid_wfs.append(wf)
    if valid_wfs:
        noise_events.append(valid_wfs)

n_noise_wfs = sum(len(e) for e in noise_events)
print(f"  Ventanas de ruido válidas: {len(noise_events)}  ({n_noise_wfs} waveforms)")

# ─── Split por evento ANTES de augmentar (evita data leakage) ─────────────────
# Split sobre EVENTOS (carpetas), no sobre waveforms individuales.
# Todas las estaciones de un mismo sismo quedan en el mismo fold.
rng_split = np.random.default_rng(42)

def event_split(n, train_frac=0.70, val_frac=0.15):
    """Índices de evento para train/val/test sin solapamiento."""
    idx     = rng_split.permutation(n)
    n_train = int(train_frac * n)
    n_val   = int(val_frac   * n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

def count_wfs(events, indices):
    return sum(len(events[i]) for i in indices)

sig_train_ev, sig_val_ev, sig_test_ev = event_split(len(signal_events))
noi_train_ev, noi_val_ev, noi_test_ev = event_split(len(noise_events))

print(f"\n  Señal  — Train: {len(sig_train_ev)} ev ({count_wfs(signal_events, sig_train_ev)} wf)"
      f"  Val: {len(sig_val_ev)} ev ({count_wfs(signal_events, sig_val_ev)} wf)"
      f"  Test: {len(sig_test_ev)} ev ({count_wfs(signal_events, sig_test_ev)} wf)")
print(f"  Ruido  — Train: {len(noi_train_ev)} ev ({count_wfs(noise_events, noi_train_ev)} wf)"
      f"  Val: {len(noi_val_ev)} ev ({count_wfs(noise_events, noi_val_ev)} wf)"
      f"  Test: {len(noi_test_ev)} ev ({count_wfs(noise_events, noi_test_ev)} wf)")

# ─── Construir all_X / all_y / all_split ──────────────────────────────────────
# split: 0 = train | 1 = val | 2 = test
all_X, all_y, all_split = [], [], []
rng_aug = np.random.default_rng(42)

# Train — señal con augmentation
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
        for aug_wf in augment_waveform(wf, rng_aug, AUG_PER_SAMPLE):   # mejora #8
            train_noi_X.append(aug_wf)

# Balancear train (submuestrear clase mayoritaria)
n_train_keep = min(len(train_sig_X), len(train_noi_X))
rng_bal      = np.random.default_rng(42)
sel_sig = rng_bal.choice(len(train_sig_X), size=n_train_keep, replace=False)
sel_noi = rng_bal.choice(len(train_noi_X), size=n_train_keep, replace=False)
for i in sel_sig:
    all_X.append(train_sig_X[i]); all_y.append(1); all_split.append(0)
for i in sel_noi:
    all_X.append(train_noi_X[i]); all_y.append(0); all_split.append(0)

# Val — solo originales, sin augmentation
for i in sig_val_ev:
    for wf in signal_events[i]:
        all_X.append(wf); all_y.append(1); all_split.append(1)
for i in noi_val_ev:
    for wf in noise_events[i]:
        all_X.append(wf); all_y.append(0); all_split.append(1)

# Test — solo originales, sin augmentation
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
print(f"\n  Train: {n_train_keep} señal + {n_train_keep} ruido = {2*n_train_keep}")
print(f"  Val  : {n_val_sig} señal + {n_val_noi} ruido")
print(f"  Test : {n_test_sig} señal + {n_test_noi} ruido")

# ─── Guardar HDF5 ─────────────────────────────────────────────────────────────
if not all_X:
    raise RuntimeError("Dataset vacío. Revisa los waveforms descargados.")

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
print("Dataset creado exitosamente")
print(f"  Total muestras  : {len(y)}")
print(f"  Señal sísmica   : {(y == 1).sum()}")
print(f"  Ruido ambiental : {(y == 0).sum()}")
print(f"  Shape X         : {X.shape}   (muestras, componentes, puntos)")
resp_status = f"activada (output={config.RESPONSE_OUTPUT})" if config.REMOVE_RESPONSE else "desactivada"
print(f"\n  Remoción de respuesta instrumental : {resp_status}")
print(f"  SNR calculado en                   : 3 componentes (mean señal / max ruido)")
print(f"  Augmentation                       : señal + ruido ({AUG_PER_SAMPLE} copias/muestra en train)")
print(f"  Descartados — sin respuesta en inv        : {discarded['no_response']}")
print(f"  Descartados — señal SNR bajo (<{SNR_MIN_DB}dB)      : {discarded['signal_low_snr']}")
print(f"  Descartados — señal LP volcánico (<{TECTONIC_HF_MIN:.0%} HF): {discarded['signal_lp_volc']}")
print(f"  Descartados — ruido SNR alto (>{SNR_NOISE_MAX}dB)      : {discarded['noise_high_snr']}")
print(f"  Descartados — ruido LP/tremor volcánico   : {discarded['noise_lp_volc']}")
print(f"  Descartados — trazas vacías               : {discarded['flat_traces']}")
print(f"\nDataset guardado en: {config.DATASET_PATH}")
