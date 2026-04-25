"""
14_download_insar_velocity.py
Downloads and processes InSAR LOS velocity (Sentinel-1) for priority
provinces of Ecuador via ASF HyP3 + asf_search.

Target provinces: Chimborazo, Tungurahua, Bolívar, Cañar, Napo, Morona Santiago.
The search uses the exact GADM 4.1 polygon of the union of the 6 provinces.

Key difference vs coherence (sentinel1_coherence.tif):
  · Coherence    → measures signal stability (not = movement)
  · LOS velocity → measures how much the ground moves in mm/yr
    (negative = moving away from satellite = subsidence/landslide)

Workflow:
  1. Load GADM level 1 → union of target provinces → WKT polygon
  2. Search Sentinel-1 IW SLC granules within polygon 2019–2024
  3. Pair acquisitions with 12–24 day separation (~1–2 S1 cycles)
  4. Select 1 pair per orbital track → maximum spatial diversity
  5. Submit INSAR jobs to ASF HyP3 (skip if tile already on disk)
  6. Wait for processing (4h timeout for up to 50 pairs)
  7. Download unw_phase.tif from each job
  8. Convert phase → LOS displacement (mm)
  9. Average all pairs → mean LOS velocity (mm/yr)
  10. Save data/geodata/insar_velocity_los.tif (EPSG:4326, full Ecuador grid)

Credentials: ASF_USER / ASF_PASSWORD in config.py
  (same as for coherence — NASA Earthdata)

Output: data/geodata/insar_velocity_los.tif
"""

import sys
import time
import zipfile
import io
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

try:
    import requests
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
except ImportError as e:
    print(f"ERROR: {e}")
    print("pip install rasterio requests")
    sys.exit(1)

try:
    import geopandas as gpd
    from shapely.ops import unary_union
except ImportError as e:
    print(f"ERROR: {e}")
    print("pip install geopandas shapely")
    sys.exit(1)

try:
    import asf_search as asf
    import hyp3_sdk as hyp3
except ImportError as e:
    print(f"ERROR: {e}")
    print("pip install asf-search hyp3-sdk")
    sys.exit(1)

from config import (
    ASF_USER, ASF_PASSWORD,
    SUSCEPTIBILITY_DOMAIN,
    S2_RESOLUTION_DEG,
)

# ─── Configuration ────────────────────────────────────────────────────────────

GEODATA_DIR  = Path("data/geodata")
GADM_L1_PATH = GEODATA_DIR / "gadm_ecuador" / "gadm41_ECU_1.shp"
OUT_PATH     = GEODATA_DIR / "insar_velocity_los.tif"
TILES_DIR    = GEODATA_DIR / "insar_velocity_tiles"
TILES_DIR.mkdir(parents=True, exist_ok=True)

# Target provinces (high landslide susceptibility)
TARGET_PROVINCES = [
    "Chimborazo", "Tungurahua", "Bolívar", "Cañar", "Napo", "Morona Santiago",
]

# Output grid: same as 11_extract_landslide_features.py (full Ecuador)
# The resulting raster is saved in the full domain coordinates for compatibility
D = SUSCEPTIBILITY_DOMAIN
LON_MIN, LAT_MIN = D["minlongitude"], D["minlatitude"]
LON_MAX, LAT_MAX = D["maxlongitude"], D["maxlatitude"]

RES    = S2_RESOLUTION_DEG
N_COLS = int(round((LON_MAX - LON_MIN) / RES))
N_ROWS = int(round((LAT_MAX - LAT_MIN) / RES))
REF_TRANSFORM = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, N_COLS, N_ROWS)

# Sentinel-1 C-band wavelength (m)
S1_WAVELENGTH_M = 0.05546

# 50 pairs = ~20+ distinct tracks → full coverage of the 6 provinces
# Existing tiles (35) are reused (auto-skip) → only new jobs
MAX_PARES = 50

# 2019-2024: more years → more tracks and frames available per province
SEARCH_START = "2019-01-01T00:00:00Z"
SEARCH_END   = "2024-06-30T23:59:59Z"

# ─── Load target provinces polygon (GADM level 1) ────────────────────────────

print("=" * 60)
print("InSAR LOS Velocity — Priority Provinces Ecuador")
print("=" * 60)
print(f"Target provinces: {', '.join(TARGET_PROVINCES)}")

if not GADM_L1_PATH.exists():
    print(f"ERROR: {GADM_L1_PATH} not found. Run 05_download_landslide_geodata.py")
    sys.exit(1)

gdf_provinces = gpd.read_file(GADM_L1_PATH)

# Flexible matching: handles accents and variants (e.g. "Bolívar" / "Bolivar")
def match_province(name, targets):
    import unicodedata
    def norm(s):
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return any(norm(t) in norm(name) or norm(name) in norm(t) for t in targets)

sel = gdf_provinces[gdf_provinces["NAME_1"].apply(lambda n: match_province(n, TARGET_PROVINCES))]

if sel.empty:
    print("ERROR: no provinces found in GADM. Available names:")
    print(gdf_provinces["NAME_1"].tolist())
    sys.exit(1)

found_names = sel["NAME_1"].tolist()
print(f"  Provinces found in GADM: {found_names}")

# Union of polygons → 1 multiregion polygon for ASF search
union_geom   = unary_union(sel.geometry)
prov_bounds  = union_geom.bounds   # (minx, miny, maxx, maxy)
PROV_LON_MIN = prov_bounds[0]
PROV_LAT_MIN = prov_bounds[1]
PROV_LON_MAX = prov_bounds[2]
PROV_LAT_MAX = prov_bounds[3]

# WKT of convex hull polygon (ASF accepts simple polygons in intersectsWith)
search_polygon_wkt = union_geom.convex_hull.wkt

print(f"  Province bbox: lat [{PROV_LAT_MIN:.2f}, {PROV_LAT_MAX:.2f}]"
      f"  lon [{PROV_LON_MIN:.2f}, {PROV_LON_MAX:.2f}]")
print(f"Output grid (full Ecuador): {N_ROWS}×{N_COLS} px  |  resolution {RES}°")


# ─── Authentication ───────────────────────────────────────────────────────────

print(f"\nAuthenticating to ASF as '{ASF_USER}'...")
try:
    session = asf.ASFSession().auth_with_creds(ASF_USER, ASF_PASSWORD)
    hyp3_client = hyp3.HyP3(username=ASF_USER, password=ASF_PASSWORD)
    print("  OK")
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)


# ─── 1. Search SLC granules ───────────────────────────────────────────────────

print(f"\n[1/6] Searching Sentinel-1 IW SLC granules ({SEARCH_START[:10]} → {SEARCH_END[:10]})...")
print(f"  Search polygon: union of {len(found_names)} provinces")

try:
    resultados = asf.search(
        platform=asf.PLATFORM.SENTINEL1,
        processingLevel=asf.PRODUCT_TYPE.SLC,
        beamMode="IW",
        intersectsWith=search_polygon_wkt,
        start=SEARCH_START,
        end=SEARCH_END,
    )
except Exception as e:
    print(f"  ERROR searching granules: {e}")
    sys.exit(1)

print(f"  Found: {len(resultados)} SLC granules")

if len(resultados) == 0:
    print("  No granules. Check credentials and region.")
    sys.exit(1)


# ─── 2. Pair granules (12 days) ───────────────────────────────────────────────

print("\n[2/6] Pairing granules (12-day separation)...")

# Group by path (track) and frame
from collections import defaultdict
grupos = defaultdict(list)
for r in resultados:
    p = r.properties
    key = (p.get("pathNumber"), p.get("frameNumber"), p.get("flightDirection"))
    t_str = p.get("startTime", "")
    try:
        t = datetime.strptime(t_str[:19], "%Y-%m-%dT%H:%M:%S")
    except Exception:
        continue
    grupos[key].append((t, r))

pares = []
for key, items in grupos.items():
    items.sort(key=lambda x: x[0])
    for i in range(len(items) - 1):
        t_ref, r_ref = items[i]
        t_sec, r_sec = items[i + 1]
        delta_days = (t_sec - t_ref).days
        # Only 12 or 24 day pairs (standard Sentinel-1 cycles)
        if 10 <= delta_days <= 26:
            pares.append((r_ref, r_sec, t_ref, t_sec))

print(f"  Valid pairs found: {len(pares)}")

if len(pares) == 0:
    print("  No valid pairs with 12-24 day separation.")
    sys.exit(1)

# Selection by orbital track diversity (pathNumber):
# Goal: 1 pair per track → different orbital geometries → maximum spatial coverage
# Within each track, choose the pair with the shortest temporal baseline (best coherence)
from collections import defaultdict as _dd
pares_por_track = _dd(list)
for r_ref, r_sec, t_ref, t_sec in pares:
    path_num = r_ref.properties.get("pathNumber", 0)
    pares_por_track[path_num].append((r_ref, r_sec, t_ref, t_sec))

tracks_ordenados = sorted(pares_por_track.keys())
print(f"  Distinct orbital tracks: {len(tracks_ordenados)}")

pares_sel = []
# First pass: 1 pair per track (shortest baseline → best coherence)
for track in tracks_ordenados:
    candidatos = sorted(pares_por_track[track],
                        key=lambda x: abs((x[3] - x[2]).days))
    pares_sel.append(candidatos[0])

# Second pass: if slots remain, add a second pair from tracks with more
n_slots = MAX_PARES - len(pares_sel)
if n_slots > 0:
    for track in tracks_ordenados:
        if n_slots <= 0:
            break
        if len(pares_por_track[track]) > 1:
            pares_sel.append(pares_por_track[track][1])
            n_slots -= 1

pares_sel = pares_sel[:MAX_PARES]
print(f"  Selected: {len(pares_sel)} pairs ({len(tracks_ordenados)} distinct tracks)")


# ─── 3. Submit INSAR jobs ─────────────────────────────────────────────────────

print("\n[3/6] Submitting jobs to ASF HyP3...")

jobs_enviados = []  # list of (Job, t_ref, t_sec, tag)
for ref_gran, sec_gran, t_ref, t_sec in pares_sel:
    nombre_ref = ref_gran.properties.get("sceneName", "")
    nombre_sec = sec_gran.properties.get("sceneName", "")
    path_num   = ref_gran.properties.get("pathNumber", "?")
    flight_dir = ref_gran.properties.get("flightDirection", "?")
    delta_d    = (t_sec - t_ref).days
    print(f"  Track {path_num} ({flight_dir}) Δ{delta_d}d: {nombre_ref[:28]}...")

    tag = f"vel_{nombre_ref[-15:]}_{nombre_sec[-15:]}"
    ya_existe = any(
        (TILES_DIR / f).exists()
        for f in [f"{tag}_unw_phase.tif", f"{tag}.tif"]
    )
    if ya_existe:
        print(f"    [SKIP] tile already on disk")
        continue

    try:
        batch = hyp3_client.submit_insar_job(
            granule1=nombre_ref,
            granule2=nombre_sec,
            name=tag,
            looks="20x4",
            apply_water_mask=True,
            include_displacement_maps=True,
        )
        job = list(batch)[0]   # submit_insar_job returns Batch with 1 Job
        jobs_enviados.append((job, t_ref, t_sec, tag))
        print(f"    Job submitted: {job.job_id}")
    except Exception as e:
        print(f"    ERROR submitting job: {e}")

print(f"\n  Jobs submitted: {len(jobs_enviados)}")

if len(jobs_enviados) == 0:
    tiles_existentes = list(TILES_DIR.glob("*_unw_phase.tif"))
    if tiles_existentes:
        print(f"  Using {len(tiles_existentes)} previously downloaded tiles")
    else:
        print("  No jobs and no previous tiles.")
        sys.exit(1)


# ─── 4. Wait for processing ───────────────────────────────────────────────────

completados = []
if jobs_enviados:
    print("\n[4/6] Waiting for processing (30–90 min per job)...")
    import hyp3_sdk as hyp3_mod
    all_batch = hyp3_mod.Batch([j for j, *_ in jobs_enviados])
    meta = {j.job_id: (t_ref, t_sec, tag) for j, t_ref, t_sec, tag in jobs_enviados}

    # 30 jobs × 90 min/job max = 2700 min → conservative 4h timeout
    try:
        finished = hyp3_client.watch(all_batch, timeout=14400, interval=120)
        for job in finished:
            if job.succeeded():
                t_ref, t_sec, tag = meta[job.job_id]
                completados.append((job, t_ref, t_sec, tag))
                print(f"  SUCCEEDED: {tag}")
            else:
                print(f"  FAILED/EXPIRED: {job.job_id}  status={job.status_code}")
    except Exception as e:
        print(f"  ERROR waiting for jobs: {e}")

    print(f"  Jobs completed: {len(completados)}")


# ─── 5. Download unw_phase.tif ────────────────────────────────────────────────

print("\n[5/6] Downloading unw_phase.tif...")

def download_unw(job, tag, session):
    """Downloads the unw_phase.tif file from the job."""
    archivos = job.files if hasattr(job, "files") else []
    url_zip = None
    for f in archivos:
        url = f["url"] if isinstance(f, dict) else getattr(f, "url", None)
        if url and url.endswith(".zip"):
            url_zip = url
            break

    if not url_zip:
        print(f"    No ZIP in job {tag}")
        return None

    resp = session.get(url_zip, stream=True)
    if resp.status_code != 200:
        print(f"    Download ERROR {resp.status_code}")
        return None

    contenido = b"".join(resp.iter_content(1024 * 1024))
    try:
        with zipfile.ZipFile(io.BytesIO(contenido)) as z:
            unw_files = [n for n in z.namelist() if "unw_phase" in n and n.endswith(".tif")]
            if not unw_files:
                print(f"    No unw_phase.tif in ZIP")
                return None
            nombre = unw_files[0]
            out_path = TILES_DIR / f"{tag}_unw_phase.tif"
            with z.open(nombre) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            return out_path
    except zipfile.BadZipFile:
        print(f"    Invalid ZIP")
        return None


pares_unw = []  # (path_tif, t_ref, t_sec)

for job, t_ref, t_sec, tag in completados:
    tif_path = TILES_DIR / f"{tag}_unw_phase.tif"
    if not tif_path.exists():
        tif_path = download_unw(job, tag, session)
    if tif_path and tif_path.exists():
        pares_unw.append((tif_path, t_ref, t_sec))
        print(f"  Downloaded: {tif_path.name}")

# Add tiles from previous runs not in jobs_enviados
for tif in TILES_DIR.glob("*_unw_phase.tif"):
    if not any(str(p[0]) == str(tif) for p in pares_unw):
        # No date info → assume 12 days (used only for spatial average)
        pares_unw.append((tif, datetime(2023, 6, 1), datetime(2023, 6, 13)))

print(f"  Tiles with phase available: {len(pares_unw)}")

if len(pares_unw) == 0:
    print("ERROR: No phase tiles available.")
    sys.exit(1)


# ─── 6. Phase → displacement → LOS velocity ──────────────────────────────────

print("\n[6/6] Computing mean LOS velocity (mm/yr)...")

vel_sum   = np.zeros((N_ROWS, N_COLS), dtype=np.float64)
vel_count = np.zeros((N_ROWS, N_COLS), dtype=np.int32)

for tif_path, t_ref, t_sec in pares_unw:
    delta_yr = max((t_sec - t_ref).days / 365.25, 1 / 365.25)

    dst = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    try:
        with rasterio.open(tif_path) as src:
            nodata = src.nodata
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=REF_TRANSFORM,
                dst_crs="EPSG:4326",
                resampling=Resampling.bilinear,
            )
    except Exception as e:
        print(f"  ERROR reprojecting {tif_path.name}: {e}")
        continue

    # Nodata mask
    valid = np.ones((N_ROWS, N_COLS), dtype=bool)
    if nodata is not None:
        valid &= (dst != nodata)
    valid &= np.isfinite(dst)
    valid &= (dst != 0)

    # Phase (radians) → LOS displacement (mm)
    # negative = moving away from satellite (subsidence / landslide)
    disp_mm = dst * (S1_WAVELENGTH_M / (4 * np.pi)) * 1000

    # Displacement (mm) → velocity (mm/yr)
    vel_mm_yr = disp_mm / delta_yr

    vel_sum[valid]   += vel_mm_yr[valid]
    vel_count[valid] += 1
    print(f"  {tif_path.name}: {valid.sum()} valid px | delta={delta_yr:.2f} yr")

# Weighted average by number of pairs
with np.errstate(invalid="ignore"):
    vel_mean = np.where(vel_count > 0, vel_sum / vel_count, np.nan).astype(np.float32)

valid_total = np.isfinite(vel_mean).sum()
if valid_total > 0:
    print(f"\n  Mean LOS velocity: {np.nanmean(vel_mean):.1f} mm/yr")
    print(f"  Range: [{np.nanmin(vel_mean):.1f}, {np.nanmax(vel_mean):.1f}] mm/yr")
    print(f"  Valid pixels: {valid_total:,} ({100*valid_total/(N_ROWS*N_COLS):.1f}%)")
else:
    print("  WARNING: No valid pixels — saving empty raster")


# ─── 7. Save GeoTIFF ──────────────────────────────────────────────────────────

profile = {
    "driver":    "GTiff",
    "dtype":     "float32",
    "width":     N_COLS,
    "height":    N_ROWS,
    "count":     1,
    "crs":       "EPSG:4326",
    "transform": REF_TRANSFORM,
    "compress":  "lzw",
    "nodata":    float("nan"),
}
with rasterio.open(OUT_PATH, "w", **profile) as dst:
    dst.write(vel_mean, 1)
    dst.update_tags(1,
        name="insar_vel_los_mm_yr",
        description="Mean Sentinel-1 LOS velocity (mm/yr). Negative=subsidence/landslide.",
        n_pairs=str(len(pares_unw)),
    )

print(f"\nLOS velocity saved: {OUT_PATH}")
print(f"  {len(pares_unw)} interferometric pairs averaged")
print("\nNext step:")
print("  Add 'insar_vel_los_mm_yr' as a feature in 11_extract_landslide_features.py")
print("  and re-run the pipeline 11 → 12 → 13")
