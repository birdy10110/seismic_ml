"""
02_download_waveforms.py
Usa ObsPy Mass Downloader para obtener:
  - Waveforms de señal : ventana alrededor de cada evento del catálogo
  - Waveforms de ruido : misma duración, 1 hora ANTES del evento

Estructura de salida:
  data/waveforms/
    signal/<YYYYMMDD_HHMMSS>/   ← MiniSEED por evento
    noise/<YYYYMMDD_HHMMSS>/
    stationxml/                  ← metadata de estaciones (compartida)
"""

import os
from obspy import UTCDateTime, read_events
from obspy.clients.fdsn.mass_downloader import (
    RectangularDomain,
    Restrictions,
    MassDownloader,
)
from tqdm import tqdm
import config

# ─── Directorios ──────────────────────────────────────────────────────────────
MSEED_SIGNAL   = os.path.join(config.WAVEFORM_DIR, "signal")
MSEED_NOISE    = os.path.join(config.WAVEFORM_DIR, "noise")
STATIONXML_DIR = os.path.join(config.WAVEFORM_DIR, "stationxml")

for d in [MSEED_SIGNAL, MSEED_NOISE, STATIONXML_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Cargar catálogo ──────────────────────────────────────────────────────────
if not os.path.exists(config.CATALOG_PATH):
    raise FileNotFoundError(
        f"No se encontró el catálogo en {config.CATALOG_PATH}.\n"
        "Ejecuta primero: python 01_fetch_catalog.py"
    )

catalog = read_events(config.CATALOG_PATH)
print(f"Catálogo cargado: {len(catalog)} eventos")

# ─── Dominio geográfico ───────────────────────────────────────────────────────
domain = RectangularDomain(
    minlatitude  = config.DOMAIN["minlatitude"],
    maxlatitude  = config.DOMAIN["maxlatitude"],
    minlongitude = config.DOMAIN["minlongitude"],
    maxlongitude = config.DOMAIN["maxlongitude"],
)

# ─── Mass Downloader (instancia única, reutilizable) ─────────────────────────
mdl = MassDownloader(providers=config.FDSN_PROVIDERS)

duration_sec = config.PRE_ORIGIN_SEC + config.POST_ORIGIN_SEC


def build_restrictions(t_start: UTCDateTime, t_end: UTCDateTime) -> Restrictions:
    return Restrictions(
        starttime    = t_start,
        endtime      = t_end,
        network      = "*",
        station      = "*",
        location     = "*",
        channel_priorities   = config.CHANNEL_PRIORITIES,
        location_priorities  = ["", "00", "10"],
        # Aceptar trazas con pequeños gaps (se rellenan en paso 03)
        reject_channels_with_gaps         = False,
        minimum_length                    = 0.90,
        # Distancia mínima entre estaciones → evita duplicados de red densa
        minimum_interstation_distance_in_m = 10_000,
    )


# ─── Descarga evento por evento ───────────────────────────────────────────────
print(f"\nDescargando waveforms para {len(catalog)} eventos...")
print(f"  Ventana señal : -{config.PRE_ORIGIN_SEC}s / +{config.POST_ORIGIN_SEC}s")
print(f"  Ventana ruido : {config.NOISE_OFFSET_SEC // 60} min antes del evento\n")

errors_signal = 0
errors_noise  = 0

for event in tqdm(catalog, unit="evento"):
    origin  = event.preferred_origin() or event.origins[0]
    ot      = origin.time                        # UTCDateTime del origen
    ev_id   = ot.strftime("%Y%m%d_%H%M%S")

    # ── Señal ──────────────────────────────────────────────────────────────
    sig_dir = os.path.join(MSEED_SIGNAL, ev_id)
    os.makedirs(sig_dir, exist_ok=True)

    try:
        mdl.download(
            domain,
            build_restrictions(ot - config.PRE_ORIGIN_SEC,
                               ot + config.POST_ORIGIN_SEC),
            mseed_storage    = sig_dir,
            stationxml_storage = STATIONXML_DIR,
        )
    except Exception as e:
        errors_signal += 1
        tqdm.write(f"[SIGNAL ERROR] {ev_id}: {e}")

    # ── Ruido ──────────────────────────────────────────────────────────────
    noise_end   = ot - config.NOISE_OFFSET_SEC
    noise_start = noise_end - duration_sec

    noise_dir = os.path.join(MSEED_NOISE, ev_id)
    os.makedirs(noise_dir, exist_ok=True)

    try:
        mdl.download(
            domain,
            build_restrictions(noise_start, noise_end),
            mseed_storage    = noise_dir,
            stationxml_storage = STATIONXML_DIR,
        )
    except Exception as e:
        errors_noise += 1
        tqdm.write(f"[NOISE  ERROR] {ev_id}: {e}")

print("\n" + "=" * 60)
print("Descarga completada")
print(f"  Errores señal : {errors_signal}")
print(f"  Errores ruido : {errors_noise}")
print(f"\nDatos guardados en: {config.WAVEFORM_DIR}")