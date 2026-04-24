"""
09_build_dataset_p_aligned.py
Construye dataset HDF5 con ventanas alineadas a la llegada de onda P.

Diferencia vs 03_build_dataset.py:
  - Usa phase_picks.json (generado por 08_download_phase_picks.py)
  - Para estaciones con pick P: ventana = [P_stream - 5s, P_stream + 55s]
    → capta la rampa pre-P + P + S + coda (igual que CRED paper)
  - Sin pick P: fallback a ventana origen-alineada (igual que 03)
  - Ruido: sin cambios (ventana fija, origin-agnostic)

Motivación (CRED paper):
  CRED usa picks manuales del NCEDC para alinear cada ventana a 0.1 s antes
  de la llegada P. Esto da al modelo señal P desde el inicio de la ventana,
  mejorando la detección en sismos distantes donde la llegada P no es inmediata.

Salida: data/dataset/seismic_dataset_paligned.h5
  (mismo formato HDF5: X, y, split — compatible con 04_train_model.py)

Uso:
  PYTHONUTF8=1 python 09_build_dataset_p_aligned.py
"""

import os
import glob
import json
import numpy as np
import h5py
from typing import Dict, List, Optional
import warnings
from obspy import read
from obspy.core.inventory import read_inventory, Inventory
from tqdm import tqdm
import config

# ─── Constantes ───────────────────────────────────────────────────────────────
SR         = config.TARGET_SAMPLING_RATE
N_SAMPLES  = int(config.WINDOW_LENGTH_SEC * SR)       # 6000 muestras (60 s)
PRE_SEC    = config.PRE_ORIGIN_SEC                     # 60 s de preámbulo en el stream
TOTAL_SAMP = int((PRE_SEC + config.POST_ORIGIN_SEC) * SR)  # 36000 muestras (360 s)

P_LEAD_SEC     = 5.0   # segundos antes de la llegada P → captura onset pre-P
SNR_MIN_DB     = 3.0
SNR_NOISE_MAX  = 15.0
AUG_PER_SAMPLE = 2
FLAT_AMP_MIN   = 0.01
ZERO_FRAC_MAX  = 0.05

PICKS_PATH  = "data/catalog/phase_picks.json"
DATASET_OUT = "data/dataset/seismic_dataset_paligned.h5"
SIGNAL_BASE = os.path.join(config.WAVEFORM_DIR, "signal")
NOISE_BASE  = os.path.join(config.WAVEFORM_DIR, "noise")

print("=" * 60)
print("Dataset P-alineado (metodología CRED)")
print("=" * 60)

# ─── Cargar picks P/S ─────────────────────────────────────────────────────────
if not os.path.exists(PICKS_PATH):
    raise FileNotFoundError(
        f"No se encontró {PICKS_PATH}\n"
        "Ejecuta primero: PYTHONUTF8=1 python 08_download_phase_picks.py"
    )
with open(PICKS_PATH, "r", encoding="utf-8") as f:
    picks_db: dict = json.load(f)

n_events_with_picks = sum(1 for v in picks_db.values() if v)
total_P = sum(1 for ev in picks_db.values() for v in ev.values() if "P_sec" in v)
print(f"Picks cargados: {len(picks_db)} eventos | {n_events_with_picks} con picks | {total_P} picks-P")

# ─── Inventario StationXML ────────────────────────────────────────────────────
INVENTORY: Optional[Inventory] = None
if config.REMOVE_RESPONSE:
    xml_files = glob.glob(os.path.join(config.STATIONXML_DIR, "*.xml"))
    if xml_files:
        print(f"Cargando inventario ({len(xml_files)} StationXML)...")
        inv = read_inventory(xml_files[0])
        for xf in xml_files[1:]:
            try:
                inv += read_inventory(xf)
            except Exception:
                pass
        INVENTORY = inv
        print(f"  {len(inv.networks)} redes, {sum(len(n) for n in inv)} estaciones")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def augment_waveform(wf: np.ndarray, rng: np.random.Generator,
                     n_augments: int = AUG_PER_SAMPLE) -> List[np.ndarray]:
    augmented = []
    for _ in range(n_augments):
        aug = wf.copy()
        shift = int(rng.integers(-500, 501))
        aug = np.roll(aug, shift, axis=1)
        noise_level = float(rng.uniform(0.01, 0.05))
        aug += rng.standard_normal(aug.shape).astype(np.float32) * noise_level
        for i in range(aug.shape[0]):
            max_amp = np.abs(aug[i]).max()
            if max_amp > 0:
                aug[i] /= max_amp
        augmented.append(aug)
    return augmented


def compute_snr_db(data: np.ndarray) -> float:
    half = len(data) // 2
    noise_rms  = np.sqrt(np.mean(data[:half] ** 2)) + 1e-12
    signal_rms = np.sqrt(np.mean(data[half:] ** 2)) + 1e-12
    return 20.0 * np.log10(signal_rms / noise_rms)


def compute_snr_3c(wf: np.ndarray):
    snrs = [compute_snr_db(wf[i]) for i in range(wf.shape[0])]
    return float(np.mean(snrs)), float(np.max(snrs))


def process_event_folder(folder: str, is_signal: bool,
                          event_key: str = "",
                          picks_ev: dict = None) -> List[np.ndarray]:
    """
    Procesa MiniSEED de una carpeta.

    Alineación de ventana (señal):
      - Con pick P: start = int(P_stream * SR) - P_LEAD_SEC * SR
        → [P_arrival - 5s, P_arrival + 55s]
      - Sin pick P: start = N_SAMPLES (= PRE_SEC*SR, inicio del origen)
        → [origen, origen + 60s] (igual que 03_build_dataset.py)

    Ruido: ventana fija primeros 60 s del stream (sin picks).
    """
    PRE_NOISE_SAMPLES = int(10 * SR)  # primeros 10 s para normalizar por RMS
    picks_ev = picks_ev or {}

    mseed_files = glob.glob(os.path.join(folder, "*.mseed"))
    if not mseed_files:
        return []

    stations: Dict[str, List[str]] = {}
    for f in mseed_files:
        base  = os.path.basename(f)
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
            st.resample(SR)
            st.taper(max_percentage=0.05)

            if INVENTORY is not None:
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*ensitivit.*differ")
                        st.remove_response(
                            inventory   = INVENTORY,
                            output      = config.RESPONSE_OUTPUT,
                            pre_filt    = config.RESPONSE_PRE_FILT,
                            water_level = 60,
                        )
                except Exception:
                    discarded["no_response"] += 1
                    continue

            st.filter("bandpass", freqmin=config.FREQMIN,
                      freqmax=config.FREQMAX, zerophase=True)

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
                continue

            # ─── Determinar ventana ───────────────────────────────────────
            if is_signal:
                sta_picks = picks_ev.get(sta_key, {})
                # Intentar coincidencia solo por código de estación si no hay exacta
                if not sta_picks:
                    for av_key, av_picks in picks_ev.items():
                        if av_key.split(".")[-1] == sta_key.split(".")[-1]:
                            sta_picks = av_picks
                            break

                if "P_stream" in sta_picks:
                    # Alinear a 5 s antes de la llegada P
                    p_stream_samp = int(sta_picks["P_stream"] * SR)
                    start = p_stream_samp - int(P_LEAD_SEC * SR)
                    start = max(start, 0)          # no salir del stream
                    discarded["p_aligned"] = discarded.get("p_aligned", 0)
                    # (contador de éxito, no de error)
                else:
                    # Fallback: alinear al origen
                    start = N_SAMPLES              # PRE_SEC * SR
            else:
                start = 0

            end = start + N_SAMPLES

            waveform = []
            valid = True
            for tr in components_found:
                full_data = tr.data.copy().astype(np.float32)

                pre_noise = full_data[:PRE_NOISE_SAMPLES]
                noise_rms = np.sqrt(np.mean(pre_noise ** 2)) + 1e-10
                full_data = full_data / noise_rms
                full_data = np.clip(full_data, -50.0, 50.0)

                if len(full_data) >= end:
                    data = full_data[start:end]
                elif len(full_data) > start:
                    segment = full_data[start:]
                    data = np.pad(segment, (0, N_SAMPLES - len(segment)))
                else:
                    valid = False
                    break

                waveform.append(data)

            if not valid:
                continue

            results.append(np.array(waveform, dtype=np.float32))

        except Exception:
            continue

    return results


# ─── Rutas ────────────────────────────────────────────────────────────────────
signal_folders = sorted(glob.glob(os.path.join(SIGNAL_BASE, "*")))
noise_folders  = sorted(glob.glob(os.path.join(NOISE_BASE,  "*")))

if not signal_folders:
    raise RuntimeError("No hay carpetas de waveforms. Ejecuta primero 02_download_waveforms.py")

print(f"\nCarpetas señal : {len(signal_folders)}")
print(f"Carpetas ruido : {len(noise_folders)}")

discarded = {"signal_low_snr": 0, "noise_high_snr": 0,
             "flat_traces": 0, "no_response": 0, "p_aligned": 0}

# ─── Procesar señal ───────────────────────────────────────────────────────────
print("\nProcesando señal sísmica (ventana P-alineada)...")
signal_events: List[List[np.ndarray]] = []
n_paligned = 0
n_fallback  = 0

for folder in tqdm(signal_folders, unit="evento"):
    event_key = os.path.basename(folder)
    picks_ev  = picks_db.get(event_key, {})
    waveforms = process_event_folder(folder, is_signal=True,
                                     event_key=event_key, picks_ev=picks_ev)
    valid_wfs = []
    for wf in waveforms:
        if np.mean(np.abs(wf)) < FLAT_AMP_MIN or np.mean(wf == 0) > ZERO_FRAC_MAX:
            discarded["flat_traces"] += 1
            continue
        snr_mean, _ = compute_snr_3c(wf)
        if snr_mean < SNR_MIN_DB:
            discarded["signal_low_snr"] += 1
            continue
        valid_wfs.append(wf)
    if valid_wfs:
        signal_events.append(valid_wfs)
        if picks_ev:
            n_paligned += len(valid_wfs)
        else:
            n_fallback += len(valid_wfs)

n_signal_wfs = sum(len(e) for e in signal_events)
print(f"  Eventos válidos  : {len(signal_events)}  ({n_signal_wfs} waveforms)")
print(f"  → P-alineados    : ~{n_paligned}  waveforms")
print(f"  → Fallback origen: ~{n_fallback}  waveforms")

# ─── Procesar ruido ───────────────────────────────────────────────────────────
print("Procesando ruido ambiental...")
noise_events: List[List[np.ndarray]] = []
for folder in tqdm(noise_folders, unit="ventana"):
    waveforms = process_event_folder(folder, is_signal=False)
    valid_wfs = []
    for wf in waveforms:
        if np.mean(np.abs(wf)) < FLAT_AMP_MIN or np.mean(wf == 0) > ZERO_FRAC_MAX:
            discarded["flat_traces"] += 1
            continue
        _, snr_max = compute_snr_3c(wf)
        if snr_max > SNR_NOISE_MAX:
            discarded["noise_high_snr"] += 1
            continue
        valid_wfs.append(wf)
    if valid_wfs:
        noise_events.append(valid_wfs)

n_noise_wfs = sum(len(e) for e in noise_events)
print(f"  Ventanas válidas : {len(noise_events)}  ({n_noise_wfs} waveforms)")

# ─── Split por evento ─────────────────────────────────────────────────────────
rng_split = np.random.default_rng(42)

def event_split(n, train_frac=0.70, val_frac=0.15):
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

# ─── Construir arrays ─────────────────────────────────────────────────────────
all_X, all_y, all_split = [], [], []
rng_aug = np.random.default_rng(42)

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
        for aug_wf in augment_waveform(wf, rng_aug, AUG_PER_SAMPLE):
            train_noi_X.append(aug_wf)

n_train_keep = min(len(train_sig_X), len(train_noi_X))
rng_bal      = np.random.default_rng(42)
sel_sig = rng_bal.choice(len(train_sig_X), size=n_train_keep, replace=False)
sel_noi = rng_bal.choice(len(train_noi_X), size=n_train_keep, replace=False)
for i in sel_sig:
    all_X.append(train_sig_X[i]); all_y.append(1); all_split.append(0)
for i in sel_noi:
    all_X.append(train_noi_X[i]); all_y.append(0); all_split.append(0)

for i in sig_val_ev:
    for wf in signal_events[i]:
        all_X.append(wf); all_y.append(1); all_split.append(1)
for i in noi_val_ev:
    for wf in noise_events[i]:
        all_X.append(wf); all_y.append(0); all_split.append(1)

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

X         = np.array(all_X,    dtype=np.float32)
y         = np.array(all_y,    dtype=np.int8)
split_arr = np.array(all_split, dtype=np.int8)

os.makedirs(os.path.dirname(DATASET_OUT), exist_ok=True)

with h5py.File(DATASET_OUT, "w") as f:
    f.create_dataset("X",     data=X,         compression="gzip", compression_opts=4)
    f.create_dataset("y",     data=y,         compression="gzip")
    f.create_dataset("split", data=split_arr, compression="gzip")
    f.attrs["description"]       = "Ecuador seismic — P-aligned windows (CRED methodology)"
    f.attrs["n_signal"]          = int((y == 1).sum())
    f.attrs["n_noise"]           = int((y == 0).sum())
    f.attrs["sampling_rate_hz"]  = SR
    f.attrs["window_length_sec"] = config.WINDOW_LENGTH_SEC
    f.attrs["p_lead_sec"]        = P_LEAD_SEC
    f.attrs["freqmin_hz"]        = config.FREQMIN
    f.attrs["freqmax_hz"]        = config.FREQMAX
    f.attrs["n_samples"]         = N_SAMPLES
    f.attrs["aug_per_sample"]    = AUG_PER_SAMPLE
    f.attrs["response_removed"]  = config.REMOVE_RESPONSE
    f.attrs["picks_source"]      = "ISC Bulletin via 08_download_phase_picks.py"

print("\n" + "=" * 60)
print("Dataset P-alineado creado")
print(f"  Total muestras : {len(y)}")
print(f"  Señal sísmica  : {(y == 1).sum()}")
print(f"  Ruido ambiental: {(y == 0).sum()}")
print(f"  Shape X        : {X.shape}")
print(f"\n  P_LEAD_SEC     : {P_LEAD_SEC} s antes de la llegada P")
print(f"  Picks usados   : ~{n_paligned} waveforms P-alineados")
print(f"  Fallback origen: ~{n_fallback} waveforms (sin pick P)")
print(f"\nGuardado en: {DATASET_OUT}")
print("\nPróximo paso — entrenar con dataset P-alineado:")
print(f"  Editar config.py: DATASET_PATH = '{DATASET_OUT}'")
print(f"  PYTHONUTF8=1 python 04_train_model.py")
