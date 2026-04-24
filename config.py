from obspy import UTCDateTime

# ─── Región geográfica: Ecuador ───────────────────────────────────────────────
DOMAIN = {
    "minlatitude":  -5.5,
    "maxlatitude":   2.0,
    "minlongitude": -82.0,
    "maxlongitude": -74.5,
}

# ─── Rango temporal ───────────────────────────────────────────────────────────
START_TIME = UTCDateTime("2014-01-01")
END_TIME   = UTCDateTime("2024-12-31T23:59:59")

# ─── Filtro de eventos ────────────────────────────────────────────────────────
MIN_MAGNITUDE = 4.0
MAX_DEPTH_KM  = 700         # incluye sismos profundos de Sudamérica

# ─── Ventanas de descarga ─────────────────────────────────────────────────────
PRE_ORIGIN_SEC  = 60        # segundos ANTES del origen  → captura ruido pre-sismo
POST_ORIGIN_SEC = 300       # segundos DESPUÉS del origen → captura P + S + coda

# ─── Ruido: desplazamiento temporal respecto al evento ────────────────────────
# Se descarga 1 hora antes del evento para evitar contaminación sísmica
NOISE_OFFSET_SEC = 3600

# ─── Procesamiento de waveforms ───────────────────────────────────────────────
TARGET_SAMPLING_RATE = 100.0   # Hz — resampling objetivo
WINDOW_LENGTH_SEC    = 60      # duración final de cada muestra ML
FREQMIN              = 1.0     # Hz — filtro pasa-banda
FREQMAX              = 20.0    # Hz

# ─── Canales (orden de prioridad) ─────────────────────────────────────────────
CHANNEL_PRIORITIES = [
    "HH[ZNE12]",   # alta frecuencia de muestreo (100-200 sps) — preferido
    "BH[ZNE12]",   # banda ancha estándar (20-40 sps)
    "EH[ZNE12]",   # corto periodo (100 sps)
    "SH[ZNE12]",   # corto periodo lento
]

# ─── Proveedores FDSN para Mass Downloader ────────────────────────────────────
# Estos centros tienen buena cobertura en Sudamérica
FDSN_PROVIDERS = ["IRIS", "USGS", "GFZ", "ORFEUS", "RESIF"]

# ─── Límite de eventos a descargar ────────────────────────────────────────────
# None = descargar todos. Empieza con 300 para probar el pipeline.
MAX_EVENTS = None   # catálogo completo

# ─── ASF HyP3 (InSAR On-Demand) ──────────────────────────────────────────────
# Credenciales NASA Earthdata — registro gratuito en urs.earthdata.nasa.gov
# Requerido por 09_download_insar.py para procesar InSAR Sentinel-1 con HyP3.
ASF_USER     = "belen22"
ASF_PASSWORD = "Domenicabelen22@"

# ─── Remoción de respuesta instrumental ──────────────────────────────────────
# Requiere StationXML en STATIONXML_DIR. Si un canal no tiene metadatos,
# la estación se descarta (mezclar datos corregidos/no corregidos sesga el modelo).
REMOVE_RESPONSE    = True          # False para desactivar y mantener comportamiento anterior
RESPONSE_OUTPUT    = "VEL"         # "DISP" | "VEL" | "ACC"
# Pre-filtro coseno (Hz) antes de deconvolucionar: evita amplificar ruido fuera de banda.
# (f1, f2, f3, f4): rampa 0→1 entre f1-f2, plano entre f2-f3, rampa 1→0 entre f3-f4.
RESPONSE_PRE_FILT  = (0.5, 1.0, 40.0, 45.0)

# ─── Rutas ────────────────────────────────────────────────────────────────────
DATA_DIR        = "data"
CATALOG_PATH    = "data/catalog/ecuador_M4plus_2014_2024.xml"
WAVEFORM_DIR    = "data/waveforms"
STATIONXML_DIR  = "data/waveforms/stationxml"
DATASET_PATH    = "data/dataset/seismic_dataset.h5"

# ─── Región extendida (susceptibilidad + deslizamientos) ──────────────────────
SUSCEPTIBILITY_DOMAIN = {
    "minlatitude":  -6.0,
    "maxlatitude":   2.5,
    "minlongitude": -82.5,
    "maxlongitude": -74.0,
}

# ─── Copernicus Data Space Ecosystem (Sentinel-2) ─────────────────────────────
# Registro gratuito en: https://dataspace.copernicus.eu/
CDSE_USER      = "belenbenites22@gmail.com"
CDSE_PASSWORD  = "Domenicabelen22@"

# Rango ampliado 3 años: captura temporadas secas múltiples y más tiles
S2_START_DATE  = "20210101"
S2_END_DATE    = "20231231"
S2_CLOUD_COVER = 40          # % máximo — Ecuador muy nublado, 20% deja muy pocos tiles

# Resolución del grid de análisis landslide (grados → ~1 km por celda)
S2_RESOLUTION_DEG = 0.01

# ─── Isolation Forest (detección deslizamientos) ──────────────────────────────
IF_CONTAMINATION = 0.03   # fracción esperada de píxeles anómalos (~deslizamientos)
IF_N_ESTIMATORS  = 400
IF_RANDOM_STATE  = 42
