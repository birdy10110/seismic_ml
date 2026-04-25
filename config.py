from obspy import UTCDateTime

# ─── Geographic region: Ecuador ───────────────────────────────────────────────
DOMAIN = {
    "minlatitude":  -5.5,
    "maxlatitude":   2.0,
    "minlongitude": -82.0,
    "maxlongitude": -74.5,
}

# ─── Time range ───────────────────────────────────────────────────────────────
START_TIME = UTCDateTime("2014-01-01")
END_TIME   = UTCDateTime("2024-12-31T23:59:59")

# ─── Event filter ─────────────────────────────────────────────────────────────
MIN_MAGNITUDE = 4.0
MAX_DEPTH_KM  = 700         # includes deep South American earthquakes

# ─── Download windows ─────────────────────────────────────────────────────────
PRE_ORIGIN_SEC  = 60        # seconds BEFORE origin → captures pre-earthquake noise
POST_ORIGIN_SEC = 300       # seconds AFTER origin  → captures P + S + coda

# ─── Noise: time offset relative to event ────────────────────────────────────
# Downloaded 1 hour before the event to avoid seismic contamination
NOISE_OFFSET_SEC = 3600

# ─── Waveform processing ──────────────────────────────────────────────────────
TARGET_SAMPLING_RATE = 100.0   # Hz — target resampling rate
WINDOW_LENGTH_SEC    = 60      # final duration of each ML sample
FREQMIN              = 1.0     # Hz — bandpass filter
FREQMAX              = 20.0    # Hz

# ─── Channels (priority order) ────────────────────────────────────────────────
CHANNEL_PRIORITIES = [
    "HH[ZNE12]",   # high sampling rate (100-200 sps) — preferred
    "BH[ZNE12]",   # standard broadband (20-40 sps)
    "EH[ZNE12]",   # short period (100 sps)
    "SH[ZNE12]",   # slow short period
]

# ─── FDSN providers for Mass Downloader ──────────────────────────────────────
# These centers have good coverage in South America
FDSN_PROVIDERS = ["IRIS", "USGS", "GFZ", "ORFEUS", "RESIF"]

# ─── Maximum events to download ───────────────────────────────────────────────
# None = download all. Start with 300 to test the pipeline.
MAX_EVENTS = None   # full catalog

# ─── ASF HyP3 (InSAR On-Demand) ──────────────────────────────────────────────
# NASA Earthdata credentials — free registration at urs.earthdata.nasa.gov
# Required by 09_download_insar.py to process Sentinel-1 InSAR with HyP3.
ASF_USER     = "belen22"
ASF_PASSWORD = "Domenicabelen22@"

# ─── Instrumental response removal ──────────────────────────────────────────
# Requires StationXML in STATIONXML_DIR. If a channel has no metadata,
# the station is discarded (mixing corrected/uncorrected data biases the model).
REMOVE_RESPONSE    = True          # False to disable and keep previous behavior
RESPONSE_OUTPUT    = "VEL"         # "DISP" | "VEL" | "ACC"
# Cosine pre-filter (Hz) before deconvolution: avoids amplifying out-of-band noise.
# (f1, f2, f3, f4): ramp 0→1 between f1-f2, flat between f2-f3, ramp 1→0 between f3-f4.
RESPONSE_PRE_FILT  = (0.5, 1.0, 40.0, 45.0)

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR        = "data"
CATALOG_PATH    = "data/catalog/ecuador_M4plus_2014_2024.xml"
WAVEFORM_DIR    = "data/waveforms"
STATIONXML_DIR  = "data/waveforms/stationxml"
DATASET_PATH    = "data/dataset/seismic_dataset.h5"

# ─── Extended region (susceptibility + landslides) ────────────────────────────
SUSCEPTIBILITY_DOMAIN = {
    "minlatitude":  -6.0,
    "maxlatitude":   2.5,
    "minlongitude": -82.5,
    "maxlongitude": -74.0,
}

# ─── Copernicus Data Space Ecosystem (Sentinel-2) ─────────────────────────────
# Free registration at: https://dataspace.copernicus.eu/
CDSE_USER      = "belenbenites22@gmail.com"
CDSE_PASSWORD  = "Domenicabelen22@"

# Extended 3-year range: captures multiple dry seasons and more tiles
S2_START_DATE  = "20210101"
S2_END_DATE    = "20231231"
S2_CLOUD_COVER = 40          # % maximum — Ecuador is very cloudy, 20% leaves too few tiles

# Landslide analysis grid resolution (degrees → ~1 km per cell)
S2_RESOLUTION_DEG = 0.01

# ─── Isolation Forest (landslide detection) ───────────────────────────────────
IF_CONTAMINATION = 0.03   # expected fraction of anomalous pixels (~landslides)
IF_N_ESTIMATORS  = 400
IF_RANDOM_STATE  = 42
