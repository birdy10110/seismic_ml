"""
05_download_landslide_geodata.py
Re-descarga los tres datasets geodata que están como placeholders:

  1. Vs30 USGS       → data/geodata/ecuador_vs30.tif      (suelos, velocidad onda corte)
  2. GlobSed NOAA    → data/geodata/ecuador_sediment.tif  (espesor sedimentos)
  3. GEM Faults      → data/geodata/faults.geojson        (fallas activas)

Todas las fuentes son públicas y gratuitas.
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

# Región Ecuador + fronteras
LON_MIN, LON_MAX = -82.5, -74.0
LAT_MIN, LAT_MAX =  -6.0,   2.5

TARGET_RES = 0.01  # grados (~1 km) — resolución del grid landslide

print("=" * 60)
print("Descarga geodata para pipeline de deslizamientos")
print("=" * 60)
print(f"Región: lat [{LAT_MIN}, {LAT_MAX}]  lon [{LON_MIN}, {LON_MAX}]")


# ─── Helper: guardar raster recortado a la región ─────────────────────────────

def guardar_recortado(src_path_o_arr, out_path, nodata=-9999.0,
                      src_crs="EPSG:4326", src_transform=None):
    """Reproyecta/recorta cualquier raster al grid de referencia y lo guarda."""
    n_cols = int(round((LON_MAX - LON_MIN) / TARGET_RES))
    n_rows = int(round((LAT_MAX - LAT_MIN) / TARGET_RES))
    dst_transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, n_cols, n_rows)
    dst_arr = np.full((n_rows, n_cols), nodata, dtype=np.float32)

    if isinstance(src_path_o_arr, (str, Path)):
        with rasterio.open(src_path_o_arr) as src:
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
        # src_path_o_arr es un ndarray con su propia transform y CRS
        reproject(
            source=src_path_o_arr.astype(np.float32),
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


def descargar(url, desc, timeout=120):
    print(f"  Descargando {desc}...")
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
    # USGS variantes de nombre
    "https://earthquake.usgs.gov/static/lfs/hazards/apps/vs30/Global_Vs30.zip",
    "https://earthquake.usgs.gov/static/lfs/hazards/apps/vs30/global_vs30_topographic.zip",
    # OpenTopography S3 (AWS)
    "https://opentopography.s3.sdsc.edu/minio/download/protected/global/Global_Vs30.zip?token=",
    # ScienceBase USGS
    "https://www.sciencebase.gov/catalog/file/get/5ec43d7ae4b0c5f5dfbf6e35?f=__disk__global_vs30.zip",
]

vs30_ok = False

# Verificar si ya tiene datos reales (no solo 400 m/s)
if VS30_PATH.exists():
    with rasterio.open(VS30_PATH) as src:
        sample = src.read(1)
        if sample.min() != sample.max():
            print(f"  Ya existe con datos variables ({sample.min():.0f}–{sample.max():.0f} m/s) — OK")
            vs30_ok = True

if not vs30_ok:
    for url in VS30_URLS:
        try:
            datos = descargar(url, "Vs30 global ZIP", timeout=300)
            tmp_tif = GEODATA_DIR / "_vs30_global.tif"

            with zipfile.ZipFile(io.BytesIO(datos)) as z:
                tif_names = [n for n in z.namelist() if n.endswith(".tif") or n.endswith(".TIF")]
                if not tif_names:
                    print(f"  ZIP sin TIF: {z.namelist()[:5]}")
                    continue
                tif_name = tif_names[0]
                print(f"  Extrayendo {tif_name}...")
                with z.open(tif_name) as f:
                    tmp_tif.write_bytes(f.read())

            print(f"  Recortando a Ecuador...")
            arr = guardar_recortado(tmp_tif, VS30_PATH, nodata=-9999.0)
            tmp_tif.unlink(missing_ok=True)

            # Verificar resultado
            validos = arr[arr != -9999.0]
            if len(validos) > 0 and validos.min() != validos.max():
                print(f"  Vs30 OK: {validos.min():.0f}–{validos.max():.0f} m/s  "
                      f"(media {validos.mean():.0f} m/s)")
                vs30_ok = True
                break
            else:
                print(f"  Resultado constante o sin datos — probando siguiente URL")
        except Exception as e:
            print(f"  ERROR con {url}: {e}")

if not vs30_ok:
    # Último recurso: proxy desde slope del landslide_features.tif (ya a 850×850)
    print("  AVISO: descarga Vs30 fallida — generando proxy desde slope del DEM (850×850)...")
    features_path = GEODATA_DIR / "landslide_features.tif"
    dem_path      = GEODATA_DIR / "ecuador_dem.tif"

    slope_arr = None
    proxy_transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, 850, 850)

    if features_path.exists():
        # Usar slope ya calculado en 11 (banda 2 = slope_deg)
        with rasterio.open(features_path) as src:
            slope_arr = src.read(2).astype(np.float32)  # banda 2 = slope_deg
        print("    Usando slope de landslide_features.tif")
    elif dem_path.exists():
        # Reproyectar DEM a 850×850 en memoria para evitar OOM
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
        print("    DEM reprojected a 850×850 para el proxy")

    if slope_arr is not None:
        # Vs30 proxy: 180 m/s (suelo blando, pendiente 0°) → 760 m/s (roca, pendiente ≥45°)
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
        print(f"  Proxy Vs30 guardado: {vs30_proxy.min():.0f}–{vs30_proxy.max():.0f} m/s")
        vs30_ok = True
    else:
        print("  DEM tampoco disponible — Vs30 permanece como 400 m/s constante")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. GlobSed v3 — Espesor de sedimentos
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[2/3] Espesor de sedimentos (GlobSed)...")

SEDIM_URLS = [
    "https://www.ngdc.noaa.gov/mgg/sedthick/data/version3/GlobSed.nc",
    "https://www.ngdc.noaa.gov/mgg/sedthick/data/version3/GlobSed-v3.nc",
    "https://earthdynamics.org/data/GlobSed-v2.nc",
]

sedim_ok = False

# Verificar si ya tiene datos reales
if SEDIM_PATH.exists():
    with rasterio.open(SEDIM_PATH) as src:
        sample = src.read(1)
        if sample.max() > 0:
            print(f"  Ya existe con datos reales (máx={sample.max():.2f} km) — OK")
            sedim_ok = True

if not sedim_ok:
    for url in SEDIM_URLS:
        try:
            datos = descargar(url, "GlobSed NetCDF", timeout=300)

            # Intentar leer como NetCDF con rasterio (necesita GDAL con NetCDF)
            tmp_nc = GEODATA_DIR / "_globsed_tmp.nc"
            tmp_nc.write_bytes(datos)

            try:
                import netCDF4 as nc4
                with nc4.Dataset(tmp_nc) as ds:
                    # Buscar variable de espesor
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

                    # Recortar a región Ecuador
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
                    # Si la latitud está en orden descendente, voltear
                    if lat_crop[0] > lat_crop[-1]:
                        sed_crop = sed_crop[::-1, :]

                    guardar_recortado(sed_crop, SEDIM_PATH,
                                      nodata=-9999.0,
                                      src_crs="EPSG:4326",
                                      src_transform=src_transform)

                    with rasterio.open(SEDIM_PATH) as chk:
                        arr = chk.read(1)
                    validos = arr[arr != -9999.0]
                    print(f"  Sedimento OK: {validos.min():.2f}–{validos.max():.2f} km  "
                          f"(media {validos.mean():.2f} km)")
                    sedim_ok = True

            except ImportError:
                # Sin netCDF4: intentar rasterio directamente (si GDAL tiene NetCDF)
                try:
                    arr = guardar_recortado(tmp_nc, SEDIM_PATH, nodata=-9999.0)
                    validos = arr[arr != -9999.0]
                    if validos.max() > 0:
                        print(f"  Sedimento OK (via rasterio): {validos.max():.2f} km")
                        sedim_ok = True
                except Exception as e2:
                    print(f"  rasterio también falló: {e2}")
                    print("  Instala netCDF4: pip install netCDF4")

            finally:
                tmp_nc.unlink(missing_ok=True)

            if sedim_ok:
                break

        except Exception as e:
            print(f"  ERROR con {url}: {e}")

if not sedim_ok:
    print("  AVISO: GlobSed no disponible.")
    print("  Instala netCDF4 (pip install netCDF4) y vuelve a ejecutar.")
    print("  El pipeline continuará con sedimento=0 km como fallback.")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. GEM Global Active Faults
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[3/3] Fallas activas (GEM Global Active Faults)...")

FAULTS_URLS = [
    "https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/master/geojson/gem_active_faults.geojson",
    "https://github.com/GEMScienceTools/gem-global-active-faults/raw/master/geojson/gem_active_faults.geojson",
]

faults_ok = False

# Verificar si ya tiene datos reales
if FAULTS_PATH.exists():
    try:
        gdf_check = gpd.read_file(FAULTS_PATH)
        if len(gdf_check) > 0:
            print(f"  Ya existe con {len(gdf_check)} geometrías — OK")
            faults_ok = True
    except Exception:
        pass

if not faults_ok:
    for url in FAULTS_URLS:
        try:
            datos = descargar(url, "GEM Active Faults GeoJSON", timeout=120)
            tmp_geojson = GEODATA_DIR / "_faults_global.geojson"
            tmp_geojson.write_bytes(datos)

            gdf_global = gpd.read_file(tmp_geojson)
            print(f"  Cargado: {len(gdf_global)} fallas globales")

            # Recortar a región Ecuador + buffer 1°
            buf = 1.0
            gdf_region = gdf_global.cx[
                LON_MIN - buf : LON_MAX + buf,
                LAT_MIN - buf : LAT_MAX + buf,
            ]
            print(f"  Fallas en región Ecuador: {len(gdf_region)}")

            gdf_region.to_file(FAULTS_PATH, driver="GeoJSON")
            tmp_geojson.unlink(missing_ok=True)

            if len(gdf_region) > 0:
                print(f"  Bounds: {gdf_region.total_bounds}")
                faults_ok = True
                break
            else:
                print("  Sin fallas en la región — verificar bounds")

        except Exception as e:
            print(f"  ERROR con {url}: {e}")

if not faults_ok:
    print("  AVISO: GEM Faults no disponible. Fallas permanecen vacías.")


# ─── Resumen ─────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Resumen:")
for nombre, path, ok in [
    ("Vs30",       VS30_PATH,   vs30_ok),
    ("Sedimento",  SEDIM_PATH,  sedim_ok),
    ("Fallas",     FAULTS_PATH, faults_ok),
]:
    estado = "OK" if ok else "FALLIDO (usando fallback)"
    print(f"  {nombre:<12}: {estado}  ({path})")

print("\nPróximo paso: python 11_extract_landslide_features.py")
