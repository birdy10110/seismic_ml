"""
01_fetch_catalog.py
Descarga el catálogo de eventos sísmicos de USGS para Ecuador M≥3.0 2022-2024.

Salida: data/catalog/ecuador_M3plus_2022_2024.xml  (formato QuakeML)
"""

import os
import numpy as np
from obspy.clients.fdsn import Client
from obspy import UTCDateTime
import config

os.makedirs(os.path.dirname(config.CATALOG_PATH), exist_ok=True)

print("=" * 60)
print("Descargando catálogo sísmico desde USGS")
print(f"  Región   : Ecuador  lat[{config.DOMAIN['minlatitude']}, {config.DOMAIN['maxlatitude']}]"
      f"  lon[{config.DOMAIN['minlongitude']}, {config.DOMAIN['maxlongitude']}]")
print(f"  Periodo  : {config.START_TIME.date} — {config.END_TIME.date}")
print(f"  Magnitud : M ≥ {config.MIN_MAGNITUDE}")
print("=" * 60)

client = Client("USGS")

# Dividir en años para evitar el límite de 20,000 eventos por request
catalogs = []
for year in range(config.START_TIME.year, config.END_TIME.year + 1):
    t_start = UTCDateTime(f"{year}-01-01")
    t_end   = min(UTCDateTime(f"{year+1}-01-01") - 1, config.END_TIME)

    print(f"  Año {year}...", end=" ", flush=True)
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
        print(f"{len(cat)} eventos")
        catalogs.append(cat)
    except Exception as e:
        print(f"ERROR: {e}")

if not catalogs:
    raise RuntimeError("No se descargó ningún evento. Verifica la conexión a Internet.")

# Unir todos los años
full_catalog = catalogs[0]
for cat in catalogs[1:]:
    full_catalog += cat

print(f"\nTotal eventos encontrados : {len(full_catalog)}")

# Limitar muestra si está configurado
if config.MAX_EVENTS and len(full_catalog) > config.MAX_EVENTS:
    step = max(1, len(full_catalog) // config.MAX_EVENTS)
    full_catalog.events = full_catalog.events[::step][: config.MAX_EVENTS]
    print(f"Muestra limitada a        : {len(full_catalog)} eventos")

full_catalog.write(config.CATALOG_PATH, format="QUAKEML")
print(f"\nCatálogo guardado en: {config.CATALOG_PATH}")

# Estadísticas
mags = [
    e.preferred_magnitude().mag
    for e in full_catalog
    if e.preferred_magnitude()
]
if mags:
    print(f"\nEstadísticas de magnitud:")
    print(f"  Min   : {min(mags):.1f}")
    print(f"  Max   : {max(mags):.1f}")
    print(f"  Media : {np.mean(mags):.2f}")
    print(f"  Mdn   : {np.median(mags):.2f}")
