"""
01_fetch_catalog.py
Downloads the seismic event catalog from USGS for Ecuador M≥4.0 2014-2024.

Output: data/catalog/ecuador_M4plus_2014_2024.xml  (QuakeML format)
"""

import os
import numpy as np
from obspy.clients.fdsn import Client
from obspy import UTCDateTime
import config

os.makedirs(os.path.dirname(config.CATALOG_PATH), exist_ok=True)

print("=" * 60)
print("Downloading seismic catalog from USGS")
print(f"  Region   : Ecuador  lat[{config.DOMAIN['minlatitude']}, {config.DOMAIN['maxlatitude']}]"
      f"  lon[{config.DOMAIN['minlongitude']}, {config.DOMAIN['maxlongitude']}]")
print(f"  Period   : {config.START_TIME.date} — {config.END_TIME.date}")
print(f"  Magnitude: M ≥ {config.MIN_MAGNITUDE}")
print("=" * 60)

client = Client("USGS")

# Split by year to avoid the 20,000 events per request limit
catalogs = []
for year in range(config.START_TIME.year, config.END_TIME.year + 1):
    t_start = UTCDateTime(f"{year}-01-01")
    t_end   = min(UTCDateTime(f"{year+1}-01-01") - 1, config.END_TIME)

    print(f"  Year {year}...", end=" ", flush=True)
    try:
        cat = client.get_events(
            starttime    = t_start,
            endtime      = t_end,
            minmagnitude = config.MIN_MAGNITUDE,
            minlatitude  = config.DOMAIN["minlatitude"],
            maxlatitude  = config.DOMAIN["maxlatitude"],
            minlongitude = config.DOMAIN["minlongitude"],
            maxlongitude = config.DOMAIN["maxlongitude"],
            maxdepth     = config.MAX_DEPTH_KM,
            orderby      = "time",
        )
        print(f"{len(cat)} events")
        catalogs.append(cat)
    except Exception as e:
        print(f"ERROR: {e}")

if not catalogs:
    raise RuntimeError("No events downloaded. Check internet connection.")

# Merge all years
full_catalog = catalogs[0]
for cat in catalogs[1:]:
    full_catalog += cat

print(f"\nTotal events found : {len(full_catalog)}")

# Limit sample if configured
if config.MAX_EVENTS and len(full_catalog) > config.MAX_EVENTS:
    step = max(1, len(full_catalog) // config.MAX_EVENTS)
    full_catalog.events = full_catalog.events[::step][: config.MAX_EVENTS]
    print(f"Sample limited to  : {len(full_catalog)} events")

full_catalog.write(config.CATALOG_PATH, format="QUAKEML")
print(f"\nCatalog saved to: {config.CATALOG_PATH}")

# Statistics
mags = [
    e.preferred_magnitude().mag
    for e in full_catalog
    if e.preferred_magnitude()
]
if mags:
    print(f"\nMagnitude statistics:")
    print(f"  Min    : {min(mags):.1f}")
    print(f"  Max    : {max(mags):.1f}")
    print(f"  Mean   : {np.mean(mags):.2f}")
    print(f"  Median : {np.median(mags):.2f}")
