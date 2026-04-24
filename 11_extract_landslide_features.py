"""
11_extract_landslide_features.py
Extrae y apila features para detección de deslizamientos con Isolation Forest.

Fuentes de datos:
  Sentinel-2 L2A 20m : B02, B03, B04, B8A, B11, B12 + índices NDVI, NDWI, BSI
  SRTM               : elevación, pendiente, aspecto, curvatura
  InSAR Sentinel-1   : coherencia VV
  Vs30 USGS          : velocidad de onda de corte (suelos blandos)
  GlobSed NOAA       : espesor de sedimentos
  GEM Faults         : distancia a fallas activas
  GPS Nevada Lab     : velocidad de deformación cortical

18 features en total → stack GeoTIFF.

Salida: data/geodata/landslide_features.tif  (18 bandas float32)
"""

import sys
import warnings
from pathlib import Path

import numpy as np

try:
    import rasterio
    from rasterio.merge import merge
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    import geopandas as gpd
    import pandas as pd
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from shapely.geometry import Point
    from shapely.ops import unary_union
except ImportError as e:
    print(f"ERROR: dependencia faltante — {e}")
    print("Instalar: pip install rasterio geopandas pandas scipy shapely")
    sys.exit(1)

from config import SUSCEPTIBILITY_DOMAIN, S2_RESOLUTION_DEG

S2_DIR      = Path("data/geodata/sentinel2")
DEM_PATH    = Path("data/geodata/ecuador_dem.tif")
INSAR_PATH  = Path("data/geodata/sentinel1_coherence.tif")
INSAR_VEL_PATH = Path("data/geodata/insar_velocity_los.tif")  # generado por 14_download_insar_velocity.py
VS30_PATH   = Path("data/geodata/ecuador_vs30.tif")
SEDIM_PATH  = Path("data/geodata/ecuador_sediment.tif")
FAULTS_PATH = Path("data/geodata/faults.geojson")
GPS_PATH    = Path("data/geodata/gps_deformation.csv")
OUT_PATH    = Path("data/geodata/landslide_features.tif")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ─── Grid de referencia ──────────────────────────────────────────────────────
D = SUSCEPTIBILITY_DOMAIN
LON_MIN, LAT_MIN = D["minlongitude"], D["minlatitude"]
LON_MAX, LAT_MAX = D["maxlongitude"], D["maxlatitude"]
RES = S2_RESOLUTION_DEG  # grados (~1 km/celda)

N_COLS = int(round((LON_MAX - LON_MIN) / RES))
N_ROWS = int(round((LAT_MAX - LAT_MIN) / RES))
REF_TRANSFORM = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, N_COLS, N_ROWS)

print("=" * 60)
print("Extracción de features — Landslide (18 features)")
print("=" * 60)
print(f"Grid destino: {N_ROWS} filas × {N_COLS} cols  ({RES}° ≈ {RES*111:.0f} km/celda)")

CELLSIZE_M = RES * 111_000  # metros por celda (aproximación ecuatorial)


# ─── Helpers ────────────────────────────────────────────────────────────────

def reproyectar_banda(src_path, band_idx=1, resampling=Resampling.bilinear,
                      mask_le_zero=True):
    """Carga una banda y la reproyecta al grid de referencia EPSG:4326."""
    dst = np.empty((N_ROWS, N_COLS), dtype=np.float32)
    with rasterio.open(src_path) as src:
        nodata = src.nodata
        reproject(
            source=rasterio.band(src, band_idx),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=REF_TRANSFORM,
            dst_crs="EPSG:4326",
            resampling=resampling,
        )
    if nodata is not None:
        dst[dst == nodata] = np.nan
    # Para rasters de reflectancia: valores ≤ 0 son nodata
    if mask_le_zero:
        dst[dst <= 0] = np.nan
    return dst


def safe_divide(a, b):
    """Índice normalizado (a-b)/(a+b) sin división por cero."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        denom = a + b
        result = np.where(np.abs(denom) > 1e-6, (a - b) / denom, np.nan)
    return result.astype(np.float32)


def nan_fill(arr, default=0.0):
    """Rellena NaN con la mediana; si toda es NaN usa default."""
    med = float(np.nanmedian(arr))
    if np.isnan(med):
        med = default
    return np.where(np.isnan(arr), med, arr).astype(np.float32)


def smooth_band(arr, sigma=1.5):
    """Suavizado gaussiano preservando bordes NaN.
    Elimina costuras entre tiles S2 de distintas fechas."""
    fill = float(np.nanmedian(arr))
    if np.isnan(fill):
        return arr
    arr_filled = np.where(np.isnan(arr), fill, arr)
    smoothed = gaussian_filter(arr_filled.astype(np.float64), sigma=sigma)
    return np.where(np.isnan(arr), np.nan, smoothed).astype(np.float32)


# ─── 1. Sentinel-2: mosaico + índices ───────────────────────────────────────
print("\n[1/6] Procesando Sentinel-2 L2A...")

safe_dirs = sorted(S2_DIR.glob("*.SAFE")) if S2_DIR.exists() else []
if not safe_dirs:
    print(f"  ADVERTENCIA: No hay productos SAFE en {S2_DIR}")
    print("  Ejecuta primero: python 10_download_sentinel2.py")
    print("  Continuando sin bandas Sentinel-2 (features espectrales = NaN)")

BAND_NAMES = ["B02", "B03", "B04", "B8A", "B11", "B12"]
band_files = {b: [] for b in BAND_NAMES}

for safe_dir in safe_dirs:
    r20m_dirs = list(safe_dir.rglob("IMG_DATA/R20m"))
    if not r20m_dirs:
        continue
    r20m = r20m_dirs[0]
    for b in BAND_NAMES:
        hits = list(r20m.glob(f"*_{b}_20m.jp2"))
        if hits:
            band_files[b].append(hits[0])

for b, files in band_files.items():
    print(f"  {b}: {len(files)} tiles")


def mosaico_banda(paths):
    """Reproyecta cada tile individualmente al grid 850×850 y combina (first valid pixel).
    Evita crear el mosaico completo en memoria (>33 GiB con 113 tiles a 20m)."""
    if not paths:
        return np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)

    result = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)
    tile   = np.empty((N_ROWS, N_COLS), dtype=np.float32)

    for p in paths:
        with rasterio.open(p) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=tile,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=REF_TRANSFORM,
                dst_crs="EPSG:4326",
                resampling=Resampling.bilinear,
            )
        # Solo rellenar celdas aún vacías con píxeles válidos de este tile
        mask = (tile > 0) & ~np.isnan(tile) & np.isnan(result)
        result[mask] = tile[mask]

    result[result <= 0] = np.nan
    return result


bandas = {}
for b in BAND_NAMES:
    print(f"  Mosaicando {b}...")
    raw = mosaico_banda(band_files[b])
    # Sentinel-2 L2A: reflectancia × 10000 → normalizar a [0,1]
    raw_norm = np.where(raw > 0, raw / 10000.0, np.nan).astype(np.float32)
    # Suavizado gaussiano para eliminar costuras entre tiles de distintas fechas
    bandas[b] = smooth_band(raw_norm, sigma=1.5)

print("  Calculando NDVI, NDWI, BSI...")
ndvi = safe_divide(bandas["B8A"], bandas["B04"])            # vegetación viva
ndwi = safe_divide(bandas["B03"], bandas["B8A"])            # humedad superficial
bsi  = safe_divide(                                          # suelo expuesto
    bandas["B11"] + bandas["B04"],
    bandas["B8A"] + bandas["B02"],
)


# ─── 2. DEM SRTM → elevación, pendiente, aspecto, curvatura ────────────────
print("\n[2/6] Procesando DEM (SRTM)...")

nan_dem = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)

if not DEM_PATH.exists():
    print(f"  ADVERTENCIA: {DEM_PATH} no encontrado — DEM features = NaN")
    elevacion = slope = aspecto_sin = aspecto_cos = curvatura = nan_dem.copy()
else:
    # mask_le_zero=False: altitudes ≤ 0 son zonas costeras válidas (nivel del mar)
    elevacion = reproyectar_banda(DEM_PATH, mask_le_zero=False)
    # Nodata del SRTM suele ser -32768 o -9999
    elevacion[elevacion < -1000] = np.nan

    dy, dx = np.gradient(elevacion, CELLSIZE_M)

    # Pendiente en grados
    slope = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2))).astype(np.float32)

    # Aspecto: componentes sin/cos para preservar circularidad (0°≡360°)
    asp_rad = np.arctan2(-dy, dx)
    aspecto_sin = np.sin(asp_rad).astype(np.float32)   # norte-sur
    aspecto_cos = np.cos(asp_rad).astype(np.float32)   # este-oeste

    # Curvatura: laplaciano del DEM
    d2x = np.gradient(dx, CELLSIZE_M, axis=1)
    d2y = np.gradient(dy, CELLSIZE_M, axis=0)
    curvatura = (d2x + d2y).astype(np.float32)

    print(f"  Elevación: media={np.nanmean(elevacion):.0f} m  "
          f"rango=[{np.nanmin(elevacion):.0f}, {np.nanmax(elevacion):.0f}]")
    print(f"  Pendiente: media={np.nanmean(slope):.1f}°  máx={np.nanmax(slope):.1f}°")
    print(f"  Aspecto: sin/cos en [-1,1]")


# ─── 3. InSAR coherencia VV + velocidad LOS ─────────────────────────────────
print("\n[3/6] Cargando datos InSAR Sentinel-1...")

if not INSAR_PATH.exists():
    print(f"  ADVERTENCIA: {INSAR_PATH} no encontrado — coherencia = NaN")
    insar = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)
else:
    insar = reproyectar_banda(INSAR_PATH, band_idx=1, mask_le_zero=False)
    insar = np.clip(insar, 0.0, 1.0)
    print(f"  Coherencia VV: media={np.nanmean(insar):.3f}  "
          f"rango=[{np.nanmin(insar):.3f}, {np.nanmax(insar):.3f}]")

if not INSAR_VEL_PATH.exists():
    print(f"  INFO: {INSAR_VEL_PATH} no encontrado — ejecuta 14_download_insar_velocity.py")
    insar_vel = None  # se excluirá del stack
else:
    insar_vel = reproyectar_banda(INSAR_VEL_PATH, band_idx=1, mask_le_zero=False)
    # Rellenar NaN con mediana (zonas sin cobertura InSAR)
    med_vel = float(np.nanmedian(insar_vel))
    insar_vel = np.where(np.isnan(insar_vel), med_vel, insar_vel).astype(np.float32)
    print(f"  Velocidad LOS: media={np.nanmean(insar_vel):.1f} mm/yr  "
          f"rango=[{np.nanmin(insar_vel):.1f}, {np.nanmax(insar_vel):.1f}]")


# ─── 4. Vs30 (velocidad onda de corte) ──────────────────────────────────────
print("\n[4/6] Cargando Vs30 USGS...")

if not VS30_PATH.exists():
    print(f"  ADVERTENCIA: {VS30_PATH} no encontrado — usando mediana 400 m/s")
    vs30 = np.full((N_ROWS, N_COLS), 400.0, dtype=np.float32)
else:
    vs30 = reproyectar_banda(VS30_PATH, mask_le_zero=False)
    vs30 = np.where(vs30 <= 0, np.nan, vs30)
    vs30 = nan_fill(vs30, 400.0)
    print(f"  Vs30: media={np.nanmean(vs30):.0f} m/s  "
          f"rango=[{np.nanmin(vs30):.0f}, {np.nanmax(vs30):.0f}]")


# ─── 5. Espesor de sedimentos ────────────────────────────────────────────────
print("\n[5/6] Cargando espesor de sedimentos (GlobSed)...")

if not SEDIM_PATH.exists():
    print(f"  ADVERTENCIA: {SEDIM_PATH} no encontrado — usando 0 km")
    sedimento = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
else:
    sedimento = reproyectar_banda(SEDIM_PATH, mask_le_zero=False)
    sedimento = np.clip(np.nan_to_num(sedimento, nan=0.0), 0.0, 20.0)
    print(f"  Sedimento: media={np.nanmean(sedimento):.2f} km  "
          f"rango=[{np.nanmin(sedimento):.2f}, {np.nanmax(sedimento):.2f}]")


# ─── 6. Distancia a fallas + GPS deformación ────────────────────────────────
print("\n[6/6] Calculando distancia a fallas y velocidad GPS...")

# Coordenadas centrales del grid para cálculos tabulares
lons_1d = np.linspace(LON_MIN + RES/2, LON_MAX - RES/2, N_COLS)
lats_1d = np.linspace(LAT_MAX - RES/2, LAT_MIN + RES/2, N_ROWS)
lon_grid, lat_grid = np.meshgrid(lons_1d, lats_1d)
lons_flat = lon_grid.ravel()
lats_flat = lat_grid.ravel()

# Distancia a fallas activas (grados → km)
dist_falla_flat = np.full(N_ROWS * N_COLS, 200.0, dtype=np.float32)
if not FAULTS_PATH.exists():
    print(f"  ADVERTENCIA: {FAULTS_PATH} no encontrado — distancia = 200 km")
else:
    try:
        gdf = gpd.read_file(FAULTS_PATH)
        if len(gdf) > 0:
            union = unary_union(gdf.geometry)
            for i, (lon_c, lat_c) in enumerate(zip(lons_flat, lats_flat)):
                dist_falla_flat[i] = Point(lon_c, lat_c).distance(union) * 111
            print(f"  Fallas: {len(gdf)} segmentos  "
                  f"dist media={dist_falla_flat.mean():.1f} km")
        else:
            print("  Sin fallas en región")
    except Exception as e:
        print(f"  ERROR fallas: {e}")

dist_falla = dist_falla_flat.reshape(N_ROWS, N_COLS).astype(np.float32)

# GPS deformación cortical (mm/yr) interpolada al grid
gps_vmag_flat = np.zeros(N_ROWS * N_COLS, dtype=np.float32)
if not GPS_PATH.exists():
    print(f"  ADVERTENCIA: {GPS_PATH} no encontrado — velocidad GPS = 0")
else:
    try:
        gps_df = pd.read_csv(GPS_PATH)
        if len(gps_df) >= 3:
            pts  = gps_df[["lon", "lat"]].values
            vals = gps_df["vmag_mm_yr"].values
            gps_vmag_flat = griddata(
                pts, vals,
                (lons_flat, lats_flat),
                method="linear",
                fill_value=float(np.nanmedian(vals)),
            ).astype(np.float32)
            gps_vmag_flat = np.nan_to_num(gps_vmag_flat, nan=float(np.nanmedian(vals)))
            print(f"  GPS: {len(gps_df)} estaciones  "
                  f"vmag media={gps_vmag_flat.mean():.1f} mm/yr")
    except Exception as e:
        print(f"  ERROR GPS: {e}")

gps_vmag = gps_vmag_flat.reshape(N_ROWS, N_COLS).astype(np.float32)


# ─── 7. Apilar features (18 base + 1 velocidad InSAR opcional) ───────────────
FEATURE_NAMES = [
    # Sentinel-2 reflectancia (6)
    "B02", "B03", "B04", "B8A", "B11", "B12",
    # Índices espectrales (3)
    "NDVI", "NDWI", "BSI",
    # Topografía DEM (5): aspecto→sin+cos para preservar circularidad
    "elevacion_m", "slope_deg", "aspecto_sin", "aspecto_cos", "curvature",
    # InSAR (1 o 2)
    "insar_coh_vv",
    # Geodata adicional (3): sedimento_km eliminado (constante 0 → no aporta)
    "vs30_ms", "dist_falla_km", "gps_vmag_mm_yr",
]

features = [
    bandas["B02"], bandas["B03"], bandas["B04"],
    bandas["B8A"], bandas["B11"], bandas["B12"],
    ndvi, ndwi, bsi,
    elevacion, slope, aspecto_sin, aspecto_cos, curvatura,
    insar,
    vs30, dist_falla, gps_vmag,
]

# Añadir velocidad InSAR si está disponible
if insar_vel is not None:
    FEATURE_NAMES.append("insar_vel_los_mm_yr")
    features.append(insar_vel)
    print(f"\n  Velocidad LOS InSAR añadida como feature #{len(features)}")

assert len(features) == len(FEATURE_NAMES), "Desajuste entre features y nombres"

N_FEATURES_BASE = 18  # 9 S2 + 5 DEM + 1 InSAR + 3 Geodata (sin velocidad LOS)
stack_full = np.stack(features, axis=0)  # (18 o 19, N_ROWS, N_COLS)

# Si la cobertura Sentinel-2 es muy baja (<10%), excluir bandas S2 del stack
s2_valid_pct = (~np.any(np.isnan(np.stack(features[:9], axis=0)), axis=0)).mean() * 100
print(f"\nCobertura Sentinel-2 (bandas 1-9): {s2_valid_pct:.1f}%")

if s2_valid_pct < 10.0:
    print("  AVISO: Cobertura S2 insuficiente — excluyendo bandas Sentinel-2 del stack.")
    print("  Ejecuta python 10_download_sentinel2.py para añadirlas.")
    features      = features[9:]       # eliminar B02,B03,B04,B8A,B11,B12,NDVI,NDWI,BSI
    FEATURE_NAMES = FEATURE_NAMES[9:]
    stack = np.stack(features, axis=0)
else:
    # Rellenar NaN en las 9 bandas S2 con la mediana de cada banda.
    # Zonas sin cobertura satelital (nubes, gaps) reciben el valor espectral
    # típico de Ecuador → no quedan en blanco ni se marcan como anómalas
    # solo por falta de imagen.
    print("  Rellenando NaN S2 con mediana por banda (zonas sin cobertura)...")
    for i in range(9):
        n_nan = int(np.isnan(features[i]).sum())
        if n_nan > 0:
            features[i] = nan_fill(features[i])
            print(f"    {FEATURE_NAMES[i]}: {n_nan:,} celdas rellenadas")
    stack = np.stack(features, axis=0)

valid_mask = ~np.any(np.isnan(stack), axis=0)
valid_pct  = 100 * valid_mask.mean()
print(f"Stack de features: {stack.shape}  ({stack.nbytes / 1e6:.1f} MB)")
print(f"Cobertura válida (todas las bandas): {valid_pct:.1f}%")


# ─── 8. Guardar GeoTIFF ──────────────────────────────────────────────────────
profile = {
    "driver":    "GTiff",
    "dtype":     "float32",
    "width":     N_COLS,
    "height":    N_ROWS,
    "count":     len(features),
    "crs":       "EPSG:4326",
    "transform": REF_TRANSFORM,
    "compress":  "lzw",
    "nodata":    float("nan"),
}
with rasterio.open(OUT_PATH, "w", **profile) as dst:
    for i, (arr, name) in enumerate(zip(features, FEATURE_NAMES), start=1):
        dst.write(arr, i)
        dst.update_tags(i, name=name)

print(f"\nFeatures guardadas: {OUT_PATH}")
print("Bandas:")
# Grupos para las 18 features base + 1 velocidad InSAR opcional
# S2×9 + DEM×5(elev,slope,sin,cos,curv) + InSAR×1 + Geodata×3(vs30,fallas,gps) + InSAR-Vel×1
GRUPOS_BASE = (
    ["Sentinel-2"] * 6 + ["Índices"] * 3 +
    ["DEM"] * 5 + ["InSAR"] + ["Geodata"] * 3 + ["InSAR-Vel"]
)
n_base = 18 + (1 if insar_vel is not None else 0)
offset = n_base - len(FEATURE_NAMES)
for i, n in enumerate(FEATURE_NAMES, start=1):
    grupo = GRUPOS_BASE[offset + i - 1]
    print(f"  {i:2d}. {n:<26} [{grupo}]")

print("\nPróximo paso: python 12_train_isolation_forest.py")
