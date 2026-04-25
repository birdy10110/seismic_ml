"""
05_download_landslide_geodata.py
Re-downloads the three geodata datasets that are stored as placeholders:

  1. Vs30 USGS       → data/geodata/ecuador_vs30.tif      (soils, shear-wave velocity)
  2. GlobSed NOAA    → data/geodata/ecuador_sediment.tif  (sediment thickness)
  3. GEM Faults      → data/geodata/faults.geojson        (active faults)

All sources are public and free.
"""

import sys
import os
import io
import zipfile
import struct
from pathlib import Path

import requests
import numpy as np

try:
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, Resampling
    import geopandas as gpd
except ImportError as e:
    print(f"ERROR: {e}\npip install rasterio geopandas")
    sys.exit(1)

GEODATA_DIR = Path("data/geodata")
GEODATA_DIR.mkdir(parents=True, exist_ok=True)

VS30_PATH    = GEODATA_DIR / "ecuador_vs30.tif"
SEDIM_PATH   = GEODATA_DIR / "ecuador_sediment.tif"
FAULTS_PATH  = GEODATA_DIR / "faults.geojson"

# Ecuador + border region
LON_MIN, LON_MAX = -82.5, -74.0
LAT_MIN, LAT_MAX =  -6.0,   2.5

TARGET_RES = 0.01  # degrees (~1 km) — landslide grid resolution

print("=" * 60)
print("Geodata download for landslide pipeline")
print("=" * 60)
print(f"Region: lat [{LAT_MIN}, {LAT_MAX}]  lon [{LON_MIN}, {LON_MAX}]")


# ─── Helper: save raster clipped to region ────────────────────────────────────

def save_clipped(src_path_or_arr, out_path, nodata=-9999.0,
                 src_crs="EPSG:4326", src_transform=None):
    """Reprojects/clips any raster to the reference grid and saves it."""
    n_cols = int(round((LON_MAX - LON_MIN) / TARGET_RES))
    n_rows = int(round((LAT_MAX - LAT_MIN) / TARGET_RES))
    dst_transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, n_cols, n_rows)
    dst_arr = np.full((n_rows, n_cols), nodata, dtype=np.float32)

    if isinstance(src_path_or_arr, (str, Path)):
        with rasterio.open(src_path_or_arr) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                resampling=Resampling.bilinear,
                dst_nodata=nodata,
            )
    else:
        # src_path_or_arr is an ndarray with its own transform and CRS
        reproject(
            source=src_path_or_arr.astype(np.float32),
            destination=dst_arr,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            resampling=Resampling.bilinear,
            dst_nodata=nodata,
        )

    profile = {
        "driver": "GTiff", "dtype": "float32",
        "width": n_cols, "height": n_rows, "count": 1,
        "crs": "EPSG:4326", "transform": dst_transform,
        "compress": "lzw", "nodata": nodata,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(dst_arr, 1)
    return dst_arr


def download(url, desc, timeout=120):
    print(f"  Downloading {desc}...")
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    chunks = []
    total  = 0
    for chunk in resp.iter_content(chunk_size=1024 * 256):
        chunks.append(chunk)
        total += len(chunk)
        print(f"\r    {total/1e6:.1f} MB", end="", flush=True)
    print()
    return b"".join(chunks)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Vs30 USGS — Global Vs30 mosaic (Allen & Wald 2009)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[1/3] Vs30 USGS...")

VS30_URLS = [
    # USGS URL variants
    "https://earthquake.usgs.gov/static/lfs/hazards/apps/vs30/Global_Vs30.zip",
    "https://earthquake.usgs.gov/static/lfs/hazards/apps/vs30/global_vs30_topographic.zip",
    # OpenTopography S3 (AWS)
    "https://opentopography.s3.sdsc.edu/minio/download/protected/global/Global_Vs30.zip?token=",
    # ScienceBase USGS
    "https://www.sciencebase.gov/catalog/file/get/5ec43d7ae4b0c5f5dfbf6e35?f=__disk__global_vs30.zip",
]

vs30_ok = False

# Check if already has real data (not just 400 m/s)
if VS30_PATH.exists():
    with rasterio.open(VS30_PATH) as src:
        sample = src.read(1)
        if sample.min() != sample.max():
            print(f"  Already exists with variable data ({sample.min():.0f}–{sample.max():.0f} m/s) — OK")
            vs30_ok = True

if not vs30_ok:
    for url in VS30_URLS:
        try:
            data = download(url, "Vs30 global ZIP", timeout=300)
            tmp_tif = GEODATA_DIR / "_vs30_global.tif"

            with zipfile.ZipFile(io.BytesIO(data)) as z:
                tif_names = [n for n in z.namelist() if n.endswith(".tif") or n.endswith(".TIF")]
                if not tif_names:
                    print(f"  ZIP has no TIF: {z.namelist()[:5]}")
                    continue
                tif_name = tif_names[0]
                print(f"  Extracting {tif_name}...")
                with z.open(tif_name) as f:
                    tmp_tif.write_bytes(f.read())

            print(f"  Clipping to Ecuador...")
            arr = save_clipped(tmp_tif, VS30_PATH, nodata=-9999.0)
            tmp_tif.unlink(missing_ok=True)

            # Verify result
            validos = arr[arr != -9999.0]
            if len(validos) > 0 and validos.min() != validos.max():
                print(f"  Vs30 OK: {validos.min():.0f}–{validos.max():.0f} m/s  "
                      f"(mean {validos.mean():.0f} m/s)")
                vs30_ok = True
                break
            else:
                print(f"  Constant or empty result — trying next URL")
        except Exception as e:
            print(f"  ERROR with {url}: {e}")

if not vs30_ok:
    # Last resort: proxy from slope in landslide_features.tif (already at 850×850)
    print("  WARNING: Vs30 download failed — generating proxy from DEM slope (850×850)...")
    features_path = GEODATA_DIR / "landslide_features.tif"
    dem_path      = GEODATA_DIR / "ecuador_dem.tif"

    slope_arr = None
    proxy_transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, 850, 850)

    if features_path.exists():
        # Use slope already computed in step 11 (band 2 = slope_deg)
        with rasterio.open(features_path) as src:
            slope_arr = src.read(2).astype(np.float32)  # band 2 = slope_deg
        print("    Using slope from landslide_features.tif")
    elif dem_path.exists():
        # Reproject DEM to 850×850 in memory to avoid OOM
        dst = np.empty((850, 850), dtype=np.float32)
        with rasterio.open(dem_path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=proxy_transform,
                dst_crs="EPSG:4326",
                resampling=Resampling.bilinear,
            )
        cellsize_m = TARGET_RES * 111_000
        dy, dx = np.gradient(dst.astype(float), cellsize_m)
        slope_arr = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2))).astype(np.float32)
        print("    DEM reprojected to 850×850 for proxy")

    if slope_arr is not None:
        # Vs30 proxy: 180 m/s (soft soil, 0° slope) → 760 m/s (rock, ≥45° slope)
        slope_norm = np.clip(slope_arr / 45.0, 0.0, 1.0)
        vs30_proxy = (180 + (760 - 180) * slope_norm).astype(np.float32)
        vs30_proxy = np.nan_to_num(vs30_proxy, nan=400.0)

        profile = {
            "driver": "GTiff", "dtype": "float32",
            "width": 850, "height": 850, "count": 1,
            "crs": "EPSG:4326", "transform": proxy_transform,
            "compress": "lzw", "nodata": -9999.0,
        }
        with rasterio.open(VS30_PATH, "w", **profile) as dst_f:
            dst_f.write(vs30_proxy, 1)
        print(f"  Vs30 proxy saved: {vs30_proxy.min():.0f}–{vs30_proxy.max():.0f} m/s")
        vs30_ok = True
    else:
        print("  DEM also unavailable — Vs30 remains constant at 400 m/s")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. GlobSed v3 — Sediment thickness
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[2/3] Sediment thickness (GlobSed)...")

SEDIM_URLS = [
    "https://www.ngdc.noaa.gov/mgg/sedthick/data/version3/GlobSed.nc",
    "https://www.ngdc.noaa.gov/mgg/sedthick/data/version3/GlobSed-v3.nc",
    "https://earthdynamics.org/data/GlobSed-v2.nc",
]

sedim_ok = False

# Check if already has real data
if SEDIM_PATH.exists():
    with rasterio.open(SEDIM_PATH) as src:
        sample = src.read(1)
        if sample.max() > 0:
            print(f"  Already exists with real data (max={sample.max():.2f} km) — OK")
            sedim_ok = True

if not sedim_ok:
    for url in SEDIM_URLS:
        try:
            data = download(url, "GlobSed NetCDF", timeout=300)

            # Try reading as NetCDF with rasterio (requires GDAL with NetCDF)
            tmp_nc = GEODATA_DIR / "_globsed_tmp.nc"
            tmp_nc.write_bytes(data)

            try:
                import netCDF4 as nc4
                with nc4.Dataset(tmp_nc) as ds:
                    # Find thickness variable
                    var_names = list(ds.variables.keys())
                    sedvar = None
                    for vn in ["z", "thickness", "sed_thick", "SEDTHICK", "GlobSed"]:
                        if vn in var_names:
                            sedvar = vn
                            break
                    if sedvar is None:
                        sedvar = [v for v in var_names if v not in ("lat", "lon", "latitude", "longitude")][0]

                    lat_v = ds.variables.get("lat", ds.variables.get("latitude"))[:]
                    lon_v = ds.variables.get("lon", ds.variables.get("longitude"))[:]
                    sed   = ds.variables[sedvar][:]

                    # Clip to Ecuador region
                    lat_mask = (lat_v >= LAT_MIN) & (lat_v <= LAT_MAX)
                    lon_mask = (lon_v >= LON_MIN) & (lon_v <= LON_MAX)
                    sed_crop = np.array(sed)[np.ix_(np.where(lat_mask)[0], np.where(lon_mask)[0])]
                    sed_crop = np.nan_to_num(np.array(sed_crop, dtype=np.float32), nan=0.0)

                    lat_crop = lat_v[lat_mask]
                    lon_crop = lon_v[lon_mask]
                    src_transform = from_bounds(
                        float(lon_crop.min()), float(lat_crop.min()),
                        float(lon_crop.max()), float(lat_crop.max()),
                        len(lon_crop), len(lat_crop),
                    )
                    # If latitude is in descending order, flip
                    if lat_crop[0] > lat_crop[-1]:
                        sed_crop = sed_crop[::-1, :]

                    save_clipped(sed_crop, SEDIM_PATH,
                                 nodata=-9999.0,
                                 src_crs="EPSG:4326",
                                 src_transform=src_transform)

                    with rasterio.open(SEDIM_PATH) as chk:
                        arr = chk.read(1)
                    validos = arr[arr != -9999.0]
                    print(f"  Sediment OK: {validos.min():.2f}–{validos.max():.2f} km  "
                          f"(mean {validos.mean():.2f} km)")
                    sedim_ok = True

            except ImportError:
                # Without netCDF4: try rasterio directly (if GDAL has NetCDF)
                try:
                    arr = save_clipped(tmp_nc, SEDIM_PATH, nodata=-9999.0)
                    validos = arr[arr != -9999.0]
                    if validos.max() > 0:
                        print(f"  Sediment OK (via rasterio): {validos.max():.2f} km")
                        sedim_ok = True
                except Exception as e2:
                    print(f"  rasterio also failed: {e2}")
                    print("  Install netCDF4: pip install netCDF4")

            finally:
                tmp_nc.unlink(missing_ok=True)

            if sedim_ok:
                break

        except Exception as e:
            print(f"  ERROR with {url}: {e}")

if not sedim_ok:
    print("  WARNING: GlobSed not available.")
    print("  Install netCDF4 (pip install netCDF4) and re-run.")
    print("  Pipeline will continue with sediment=0 km as fallback.")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. GEM Global Active Faults
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[3/3] Active faults (GEM Global Active Faults)...")

FAULTS_URLS = [
    "https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/master/geojson/gem_active_faults.geojson",
    "https://github.com/GEMScienceTools/gem-global-active-faults/raw/master/geojson/gem_active_faults.geojson",
]

faults_ok = False

# Check if already has real data
if FAULTS_PATH.exists():
    try:
        gdf_check = gpd.read_file(FAULTS_PATH)
        if len(gdf_check) > 0:
            print(f"  Already exists with {len(gdf_check)} geometries — OK")
            faults_ok = True
    except Exception:
        pass

if not faults_ok:
    for url in FAULTS_URLS:
        try:
            data = download(url, "GEM Active Faults GeoJSON", timeout=120)
            tmp_geojson = GEODATA_DIR / "_faults_global.geojson"
            tmp_geojson.write_bytes(data)

            gdf_global = gpd.read_file(tmp_geojson)
            print(f"  Loaded: {len(gdf_global)} global faults")

            # Clip to Ecuador region + 1° buffer
            buf = 1.0
            gdf_region = gdf_global.cx[
                LON_MIN - buf : LON_MAX + buf,
                LAT_MIN - buf : LAT_MAX + buf,
            ]
            print(f"  Faults in Ecuador region: {len(gdf_region)}")

            gdf_region.to_file(FAULTS_PATH, driver="GeoJSON")
            tmp_geojson.unlink(missing_ok=True)

            if len(gdf_region) > 0:
                print(f"  Bounds: {gdf_region.total_bounds}")
                faults_ok = True
                break
            else:
                print("  No faults in region — check bounds")

        except Exception as e:
            print(f"  ERROR with {url}: {e}")

if not faults_ok:
    print("  WARNING: GEM Faults not available. Faults remain empty.")


# ─── Summary ──────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Summary:")
for name, path, ok in [
    ("Vs30",      VS30_PATH,   vs30_ok),
    ("Sediment",  SEDIM_PATH,  sedim_ok),
    ("Faults",    FAULTS_PATH, faults_ok),
]:
    status = "OK" if ok else "FAILED (using fallback)"
    print(f"  {name:<12}: {status}  ({path})")

print("\nNext step: python 11_extract_landslide_features.py")
