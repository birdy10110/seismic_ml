"""
02_download_waveforms.py
Uses ObsPy Mass Downloader to fetch:
  - Signal waveforms : window around each catalog event
  - Noise waveforms  : same duration, 1 hour BEFORE the event

Output structure:
  data/waveforms/
    signal/<YYYYMMDD_HHMMSS>/   ← MiniSEED per event
    noise/<YYYYMMDD_HHMMSS>/
    stationxml/                  ← station metadata (shared)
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

# ─── Directories ──────────────────────────────────────────────────────────────
MSEED_SIGNAL   = os.path.join(config.WAVEFORM_DIR, "signal")
MSEED_NOISE    = os.path.join(config.WAVEFORM_DIR, "noise")
STATIONXML_DIR = os.path.join(config.WAVEFORM_DIR, "stationxml")

for d in [MSEED_SIGNAL, MSEED_NOISE, STATIONXML_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Load catalog ─────────────────────────────────────────────────────────────
if not os.path.exists(config.CATALOG_PATH):
    raise FileNotFoundError(
        f"Catalog not found at {config.CATALOG_PATH}.\n"
        "Run first: python 01_fetch_catalog.py"
    )

catalog = read_events(config.CATALOG_PATH)
print(f"Catalog loaded: {len(catalog)} events")

# ─── Geographic domain ────────────────────────────────────────────────────────
domain = RectangularDomain(
    minlatitude  = config.DOMAIN["minlatitude"],
    maxlatitude  = config.DOMAIN["maxlatitude"],
    minlongitude = config.DOMAIN["minlongitude"],
    maxlongitude = config.DOMAIN["maxlongitude"],
)

# ─── Mass Downloader (single instance, reusable) ─────────────────────────────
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
        # Accept traces with small gaps (filled in step 03)
        reject_channels_with_gaps         = False,
        minimum_length                    = 0.90,
        # Minimum distance between stations → avoids duplicates from dense networks
        minimum_interstation_distance_in_m = 10_000,
    )


# ─── Download event by event ──────────────────────────────────────────────────
print(f"\nDownloading waveforms for {len(catalog)} events...")
print(f"  Signal window : -{config.PRE_ORIGIN_SEC}s / +{config.POST_ORIGIN_SEC}s")
print(f"  Noise window  : {config.NOISE_OFFSET_SEC // 60} min before the event\n")

errors_signal = 0
errors_noise  = 0

for event in tqdm(catalog, unit="event"):
    origin  = event.preferred_origin() or event.origins[0]
    ot      = origin.time                        # UTCDateTime of origin
    ev_id   = ot.strftime("%Y%m%d_%H%M%S")

    # ── Signal ────────────────────────────────────────────────────────────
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

    # ── Noise ─────────────────────────────────────────────────────────────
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
print("Download complete")
print(f"  Signal errors : {errors_signal}")
print(f"  Noise errors  : {errors_noise}")
print(f"\nData saved to: {config.WAVEFORM_DIR}")
