"""
14_download_insar_velocity.py
Descarga y procesa velocidad LOS InSAR (Sentinel-1) para provincias
prioritarias de Ecuador via ASF HyP3 + asf_search.

Provincias objetivo: Chimborazo, Tungurahua, Bolívar, Cañar, Napo, Morona Santiago.
La búsqueda usa el polígono exacto GADM 4.1 de la unión de las 6 provincias.

Diferencia clave con la coherencia (sentinel1_coherence.tif):
  · Coherencia   → mide estabilidad de la señal (no = movimiento)
  · Velocidad LOS → mide cuánto se mueve el suelo en mm/año
    (negativo = alejándose del satélite = subsidencia/deslizamiento)

Flujo:
  1. Cargar GADM nivel 1 → unión de provincias objetivo → polígono WKT
  2. Buscar granulas Sentinel-1 IW SLC dentro del polígono 2019–2024
  3. Emparejar adquisiciones con 12–24 días de separación (~1–2 ciclos S1)
  4. Seleccionar 1 par por track orbital → máxima diversidad espacial
  5. Enviar jobs INSAR a ASF HyP3 (skip si tile ya existe en disco)
  6. Esperar procesamiento (timeout 4h para hasta 50 pares)
  7. Descargar unw_phase.tif de cada job
  8. Convertir fase → desplazamiento LOS (mm)
  9. Promediar todos los pares → velocidad media LOS (mm/año)
  10. Guardar data/geodata/insar_velocity_los.tif (EPSG:4326, grid completo Ecuador)

Credenciales: ASF_USER / ASF_PASSWORD en config.py
  (mismas que para coherencia — NASA Earthdata)

Salida: data/geodata/insar_velocity_los.tif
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

# ─── Configuración ───────────────────────────────────────────────────────────

GEODATA_DIR  = Path("data/geodata")
GADM_L1_PATH = GEODATA_DIR / "gadm_ecuador" / "gadm41_ECU_1.shp"
OUT_PATH     = GEODATA_DIR / "insar_velocity_los.tif"
TILES_DIR    = GEODATA_DIR / "insar_velocity_tiles"
TILES_DIR.mkdir(parents=True, exist_ok=True)

# Provincias prioritarias (alta susceptibilidad a deslizamientos)
TARGET_PROVINCES = [
    "Chimborazo", "Tungurahua", "Bolívar", "Cañar", "Napo", "Morona Santiago",
]

# Grid de salida: mismo que 11_extract_landslide_features.py (Ecuador completo)
# El raster resultante se guarda en coordenadas del dominio completo para compatibilidad
D = SUSCEPTIBILITY_DOMAIN
LON_MIN, LAT_MIN = D["minlongitude"], D["minlatitude"]
LON_MAX, LAT_MAX = D["maxlongitude"], D["maxlatitude"]

RES    = S2_RESOLUTION_DEG
N_COLS = int(round((LON_MAX - LON_MIN) / RES))
N_ROWS = int(round((LAT_MAX - LAT_MIN) / RES))
REF_TRANSFORM = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, N_COLS, N_ROWS)

# Sentinel-1 C-band wavelength (m)
S1_WAVELENGTH_M = 0.05546

# 50 pares = ~20+ tracks distintos → cobertura completa de las 6 provincias
# Los tiles existentes (35) se reutilizan (skip automático) → solo nuevos jobs
MAX_PARES = 50

# 2019-2024: más años → más tracks y frames disponibles por provincia
SEARCH_START = "2019-01-01T00:00:00Z"
SEARCH_END   = "2024-06-30T23:59:59Z"

# ─── Cargar polígono de provincias objetivo (GADM nivel 1) ───────────────────

print("=" * 60)
print("Velocidad LOS InSAR — Provincias prioritarias Ecuador")
print("=" * 60)
print(f"Provincias objetivo: {', '.join(TARGET_PROVINCES)}")

if not GADM_L1_PATH.exists():
    print(f"ERROR: {GADM_L1_PATH} no encontrado. Ejecuta 05_download_landslide_geodata.py")
    sys.exit(1)

gdf_provinces = gpd.read_file(GADM_L1_PATH)

# Matching flexible: maneja acentos y variantes (e.g. "Bolívar" / "Bolivar")
def match_province(name, targets):
    import unicodedata
    def norm(s):
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return any(norm(t) in norm(name) or norm(name) in norm(t) for t in targets)

sel = gdf_provinces[gdf_provinces["NAME_1"].apply(lambda n: match_province(n, TARGET_PROVINCES))]

if sel.empty:
    print("ERROR: ninguna provincia encontrada en GADM. Nombres disponibles:")
    print(gdf_provinces["NAME_1"].tolist())
    sys.exit(1)

found_names = sel["NAME_1"].tolist()
print(f"  Provincias encontradas en GADM: {found_names}")

# Unión de los polígonos → 1 polígono multiregión para la búsqueda ASF
union_geom   = unary_union(sel.geometry)
prov_bounds  = union_geom.bounds   # (minx, miny, maxx, maxy)
PROV_LON_MIN = prov_bounds[0]
PROV_LAT_MIN = prov_bounds[1]
PROV_LON_MAX = prov_bounds[2]
PROV_LAT_MAX = prov_bounds[3]

# WKT del polígono convex hull (ASF acepta polígonos simples en intersectsWith)
search_polygon_wkt = union_geom.convex_hull.wkt

print(f"  Bbox provincias: lat [{PROV_LAT_MIN:.2f}, {PROV_LAT_MAX:.2f}]"
      f"  lon [{PROV_LON_MIN:.2f}, {PROV_LON_MAX:.2f}]")
print(f"Grid salida (Ecuador completo): {N_ROWS}×{N_COLS} px  |  resolución {RES}°")


# ─── Autenticación ────────────────────────────────────────────────────────────

print(f"\nAutenticando en ASF como '{ASF_USER}'...")
try:
    session = asf.ASFSession().auth_with_creds(ASF_USER, ASF_PASSWORD)
    hyp3_client = hyp3.HyP3(username=ASF_USER, password=ASF_PASSWORD)
    print("  OK")
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)


# ─── 1. Buscar granulas SLC ──────────────────────────────────────────────────

print(f"\n[1/6] Buscando granulas Sentinel-1 IW SLC ({SEARCH_START[:10]} → {SEARCH_END[:10]})...")
print(f"  Polígono de búsqueda: unión de {len(found_names)} provincias")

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
    print(f"  ERROR buscando granulas: {e}")
    sys.exit(1)

print(f"  Encontradas: {len(resultados)} granulas SLC")

if len(resultados) == 0:
    print("  Sin granulas. Verifica credenciales y región.")
    sys.exit(1)


# ─── 2. Emparejar granulas (12 días) ─────────────────────────────────────────

print("\n[2/6] Emparejando granulas (separación 12 días)...")

# Agrupar por path (track) y frame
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
        # Solo pares de 12 o 24 días (ciclos estándar de Sentinel-1)
        if 10 <= delta_days <= 26:
            pares.append((r_ref, r_sec, t_ref, t_sec))

print(f"  Pares válidos encontrados: {len(pares)}")

if len(pares) == 0:
    print("  Sin pares válidos con separación 12-24 días.")
    sys.exit(1)

# Selección por diversidad de tracks orbitales (pathNumber):
# Objetivo: 1 par por track → distintas geometrías orbitales → máxima cobertura espacial
# Dentro de cada track se elige el par con baseline temporal más corto (mejor coherencia)
from collections import defaultdict as _dd
pares_por_track = _dd(list)
for r_ref, r_sec, t_ref, t_sec in pares:
    path_num = r_ref.properties.get("pathNumber", 0)
    pares_por_track[path_num].append((r_ref, r_sec, t_ref, t_sec))

tracks_ordenados = sorted(pares_por_track.keys())
print(f"  Tracks orbitales distintos: {len(tracks_ordenados)}")

pares_sel = []
# Primera pasada: 1 par por track (el de baseline más corto → mejor coherencia)
for track in tracks_ordenados:
    candidatos = sorted(pares_por_track[track],
                        key=lambda x: abs((x[3] - x[2]).days))
    pares_sel.append(candidatos[0])

# Segunda pasada: si quedan cupos, añadir un segundo par de tracks que tengan más
n_slots = MAX_PARES - len(pares_sel)
if n_slots > 0:
    for track in tracks_ordenados:
        if n_slots <= 0:
            break
        if len(pares_por_track[track]) > 1:
            pares_sel.append(pares_por_track[track][1])
            n_slots -= 1

pares_sel = pares_sel[:MAX_PARES]
print(f"  Seleccionados: {len(pares_sel)} pares ({len(tracks_ordenados)} tracks distintos)")


# ─── 3. Enviar jobs INSAR_ISCE_BURST ─────────────────────────────────────────

print("\n[3/6] Enviando jobs a ASF HyP3...")

jobs_enviados = []  # lista de (Job, t_ref, t_sec, tag)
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
        print(f"    [SKIP] tile ya existe en disco")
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
        job = list(batch)[0]   # submit_insar_job retorna Batch con 1 Job
        jobs_enviados.append((job, t_ref, t_sec, tag))
        print(f"    Job enviado: {job.job_id}")
    except Exception as e:
        print(f"    ERROR enviando job: {e}")

print(f"\n  Jobs enviados: {len(jobs_enviados)}")

if len(jobs_enviados) == 0:
    tiles_existentes = list(TILES_DIR.glob("*_unw_phase.tif"))
    if tiles_existentes:
        print(f"  Usando {len(tiles_existentes)} tiles ya descargados")
    else:
        print("  No hay jobs ni tiles previos.")
        sys.exit(1)


# ─── 4. Esperar procesamiento ─────────────────────────────────────────────────

completados = []
if jobs_enviados:
    print("\n[4/6] Esperando procesamiento (30–90 min por job)...")
    import hyp3_sdk as hyp3_mod
    all_batch = hyp3_mod.Batch([j for j, *_ in jobs_enviados])
    meta = {j.job_id: (t_ref, t_sec, tag) for j, t_ref, t_sec, tag in jobs_enviados}

    # 30 jobs × 90 min/job máximo = 2700 min → timeout conservador 4h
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
        print(f"  ERROR esperando jobs: {e}")

    print(f"  Jobs completados: {len(completados)}")


# ─── 5. Descargar unw_phase.tif ──────────────────────────────────────────────

print("\n[5/6] Descargando unw_phase.tif...")

def descargar_unw(job, tag, session):
    """Descarga el archivo unw_phase.tif del job."""
    archivos = job.files if hasattr(job, "files") else []
    url_zip = None
    for f in archivos:
        url = f["url"] if isinstance(f, dict) else getattr(f, "url", None)
        if url and url.endswith(".zip"):
            url_zip = url
            break

    if not url_zip:
        print(f"    Sin ZIP en job {tag}")
        return None

    resp = session.get(url_zip, stream=True)
    if resp.status_code != 200:
        print(f"    ERROR descarga {resp.status_code}")
        return None

    contenido = b"".join(resp.iter_content(1024 * 1024))
    try:
        with zipfile.ZipFile(io.BytesIO(contenido)) as z:
            unw_files = [n for n in z.namelist() if "unw_phase" in n and n.endswith(".tif")]
            if not unw_files:
                print(f"    Sin unw_phase.tif en ZIP")
                return None
            nombre = unw_files[0]
            out_path = TILES_DIR / f"{tag}_unw_phase.tif"
            with z.open(nombre) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            return out_path
    except zipfile.BadZipFile:
        print(f"    ZIP inválido")
        return None


pares_unw = []  # (path_tif, t_ref, t_sec)

for job, t_ref, t_sec, tag in completados:
    tif_path = TILES_DIR / f"{tag}_unw_phase.tif"
    if not tif_path.exists():
        tif_path = descargar_unw(job, tag, session)
    if tif_path and tif_path.exists():
        pares_unw.append((tif_path, t_ref, t_sec))
        print(f"  Descargado: {tif_path.name}")

# Añadir tiles de ejecuciones previas que no pasaron por jobs_enviados
for tif in TILES_DIR.glob("*_unw_phase.tif"):
    if not any(str(p[0]) == str(tif) for p in pares_unw):
        # Sin info de fechas → asumir 12 días (se usará solo para promedio espacial)
        pares_unw.append((tif, datetime(2023, 6, 1), datetime(2023, 6, 13)))

print(f"  Tiles con fase disponibles: {len(pares_unw)}")

if len(pares_unw) == 0:
    print("ERROR: Sin tiles de fase disponibles.")
    sys.exit(1)


# ─── 6. Fase → desplazamiento → velocidad LOS ────────────────────────────────

print("\n[6/6] Calculando velocidad LOS media (mm/año)...")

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
        print(f"  ERROR reproyectando {tif_path.name}: {e}")
        continue

    # Máscara de nodata
    valid = np.ones((N_ROWS, N_COLS), dtype=bool)
    if nodata is not None:
        valid &= (dst != nodata)
    valid &= np.isfinite(dst)
    valid &= (dst != 0)

    # Fase (radianes) → desplazamiento LOS (mm)
    # negativo = alejándose del satélite (subsidencia / deslizamiento)
    disp_mm = dst * (S1_WAVELENGTH_M / (4 * np.pi)) * 1000

    # Desplazamiento (mm) → velocidad (mm/año)
    vel_mm_yr = disp_mm / delta_yr

    vel_sum[valid]   += vel_mm_yr[valid]
    vel_count[valid] += 1
    print(f"  {tif_path.name}: {valid.sum()} px válidos | delta={delta_yr:.2f} yr")

# Promedio ponderado por número de pares
with np.errstate(invalid="ignore"):
    vel_mean = np.where(vel_count > 0, vel_sum / vel_count, np.nan).astype(np.float32)

valid_total = np.isfinite(vel_mean).sum()
if valid_total > 0:
    print(f"\n  Velocidad LOS media: {np.nanmean(vel_mean):.1f} mm/año")
    print(f"  Rango: [{np.nanmin(vel_mean):.1f}, {np.nanmax(vel_mean):.1f}] mm/año")
    print(f"  Píxeles válidos: {valid_total:,} ({100*valid_total/(N_ROWS*N_COLS):.1f}%)")
else:
    print("  AVISO: Sin píxeles válidos — guardando raster vacío")


# ─── 7. Guardar GeoTIFF ───────────────────────────────────────────────────────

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
        description="Velocidad LOS Sentinel-1 media (mm/año). Negativo=subsidencia/deslizamiento.",
        n_pairs=str(len(pares_unw)),
    )

print(f"\nVelocidad LOS guardada: {OUT_PATH}")
print(f"  {len(pares_unw)} pares interferométricos promediados")
print("\nPróximo paso:")
print("  Añade 'insar_vel_los_mm_yr' como feature en 11_extract_landslide_features.py")
print("  y vuelve a ejecutar el pipeline 11 → 12 → 13")
