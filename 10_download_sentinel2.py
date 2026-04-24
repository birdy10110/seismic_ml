"""
10_download_sentinel2.py
Descarga imágenes Sentinel-2 L2A para Ecuador vía CDSE OData API.
Reemplaza sentinelsat (usa el API obsoleto de SciHub, cerrado 2023).

Credenciales: CDSE_USER / CDSE_PASSWORD en config.py
Registro gratuito en: https://dataspace.copernicus.eu/

Descarga solo las bandas 20m (B02, B03, B04, B8A, B11, B12) por tile
extrayendo selectivamente del ZIP para reducir uso de disco.

Salida: data/geodata/sentinel2/<PRODUCTO>.SAFE/
"""

import os
import sys
import io
import re
import zipfile
import time
from pathlib import Path

import requests

from config import (
    CDSE_USER, CDSE_PASSWORD,
    S2_START_DATE, S2_END_DATE, S2_CLOUD_COVER,
    SUSCEPTIBILITY_DOMAIN,
)

S2_DIR = Path("data/geodata/sentinel2")
S2_DIR.mkdir(parents=True, exist_ok=True)

D = SUSCEPTIBILITY_DOMAIN
LON_MIN, LAT_MIN = D["minlongitude"], D["minlatitude"]
LON_MAX, LAT_MAX = D["maxlongitude"], D["maxlatitude"]

# WKT del bounding box Ecuador
FOOTPRINT_WKT = (
    f"POLYGON(({LON_MIN} {LAT_MIN}, {LON_MAX} {LAT_MIN}, "
    f"{LON_MAX} {LAT_MAX}, {LON_MIN} {LAT_MAX}, {LON_MIN} {LAT_MIN}))"
)

TOKEN_URL  = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
SEARCH_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({id})/$value"

print("=" * 60)
print("Descarga Sentinel-2 L2A — Ecuador (CDSE OData API)")
print("=" * 60)
print(f"Región  : lat [{LAT_MIN}, {LAT_MAX}]  lon [{LON_MIN}, {LON_MAX}]")
print(f"Período : {S2_START_DATE} → {S2_END_DATE}")
print(f"Nubosidad máx: {S2_CLOUD_COVER}%")

if not CDSE_USER or not CDSE_PASSWORD:
    print("\nERROR: Credenciales vacías en config.py")
    print("  Registro gratuito en: https://dataspace.copernicus.eu/")
    sys.exit(1)


# ─── Autenticación OAuth2 con renovación automática ─────────────────────────

_token_data = {"token": None, "expires_at": 0.0}

def get_token(silent=False):
    """Obtiene o renueva el token si faltan menos de 60s para expirar."""
    now = time.time()
    if _token_data["token"] and now < _token_data["expires_at"] - 60:
        return _token_data["token"]

    if not silent:
        print(f"\nAutenticando como '{CDSE_USER}'...")
    resp = requests.post(
        TOKEN_URL,
        data={
            "client_id":  "cdse-public",
            "username":   CDSE_USER,
            "password":   CDSE_PASSWORD,
            "grant_type": "password",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        print(f"ERROR de autenticación ({resp.status_code}): {resp.text[:200]}")
        print("Verifica CDSE_USER / CDSE_PASSWORD en config.py")
        sys.exit(1)
    data = resp.json()
    _token_data["token"]      = data["access_token"]
    _token_data["expires_at"] = now + data.get("expires_in", 600)
    if not silent:
        print("  Autenticación OK")
    return _token_data["token"]


# ─── Búsqueda de productos ───────────────────────────────────────────────────

def _ventanas_semestrales(start_str, end_str):
    """Genera ventanas de 6 meses entre start_str y end_str (YYYYMMDD)."""
    from datetime import date, timedelta
    inicio = date(int(start_str[:4]), int(start_str[4:6]), int(start_str[6:8]))
    fin    = date(int(end_str[:4]),   int(end_str[4:6]),   int(end_str[6:8]))
    cur = inicio
    while cur < fin:
        # avanzar 6 meses
        mes_fin = cur.month + 6
        anio_fin = cur.year + (mes_fin - 1) // 12
        mes_fin  = (mes_fin - 1) % 12 + 1
        prox = date(anio_fin, mes_fin, 1) - timedelta(days=1)
        prox = min(prox, fin)
        yield cur.strftime("%Y-%m-%dT00:00:00.000Z"), prox.strftime("%Y-%m-%dT23:59:59.000Z")
        cur = prox + timedelta(days=1)


def buscar_ventana(token, max_cloud, start_iso, end_iso):
    """Busca productos en una ventana temporal concreta con reintentos."""
    filtro = " and ".join([
        "Collection/Name eq 'SENTINEL-2'",
        "Attributes/OData.CSC.StringAttribute/any("
        "att:att/Name eq 'productType' and "
        "att/OData.CSC.StringAttribute/Value eq 'S2MSI2A')",
        f"OData.CSC.Intersects(area=geography'SRID=4326;{FOOTPRINT_WKT}')",
        f"ContentDate/Start gt {start_iso}",
        f"ContentDate/Start lt {end_iso}",
        f"Attributes/OData.CSC.DoubleAttribute/any("
        f"att:att/Name eq 'cloudCover' and "
        f"att/OData.CSC.DoubleAttribute/Value lt {max_cloud}.0)",
    ])

    headers = {"Authorization": f"Bearer {token}"}
    productos = []
    url = SEARCH_URL
    params = {"$filter": filtro, "$top": 100, "$orderby": "ContentDate/Start asc",
              "$expand": "Attributes"}

    while url:
        for intento in range(3):
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=120)
                break
            except requests.exceptions.Timeout:
                if intento == 2:
                    print(f"    Timeout persistente — saltando ventana")
                    return productos
                time.sleep(10)
        if resp.status_code != 200:
            print(f"    ERROR búsqueda ({resp.status_code}): {resp.text[:200]}")
            break
        data = resp.json()
        productos.extend(data.get("value", []))
        url    = data.get("@odata.nextLink")
        params = None
    return productos


def buscar_productos(token, max_cloud):
    """Busca en ventanas semestrales para evitar timeouts con rangos largos."""
    todos = []
    for start_iso, end_iso in _ventanas_semestrales(S2_START_DATE, S2_END_DATE):
        print(f"  Buscando {start_iso[:10]} → {end_iso[:10]} ...", end=" ", flush=True)
        lote = buscar_ventana(token, max_cloud, start_iso, end_iso)
        print(f"{len(lote)} productos")
        todos.extend(lote)
        time.sleep(2)  # pausa cortés entre ventanas
    return todos


def extraer_tile(nombre):
    m = re.search(r"_T([0-9]{2}[A-Z]{3})_", str(nombre))
    return m.group(1) if m else "UNKN"


# ─── Descarga selectiva (solo bandas 20m) ────────────────────────────────────

def descargar_producto(producto_id, nombre, tile, max_reintentos=3):
    url      = DOWNLOAD_URL.format(id=producto_id)
    # El nombre de la API ya incluye .SAFE — no duplicar
    safe_name = nombre if nombre.endswith(".SAFE") else f"{nombre}.SAFE"
    safe_dir  = S2_DIR / safe_name

    for intento in range(1, max_reintentos + 1):
        token   = get_token(silent=True)   # renueva si está por expirar
        headers = {"Authorization": f"Bearer {token}"}
        print(f"    Descargando ZIP ({nombre})... [intento {intento}/{max_reintentos}]")
        try:
            resp = requests.get(url, headers=headers, stream=True, timeout=600)
            if resp.status_code == 401:
                # Token expirado a pesar de la renovación — forzar reautenticación
                _token_data["expires_at"] = 0.0
                token   = get_token(silent=True)
                headers = {"Authorization": f"Bearer {token}"}
                resp    = requests.get(url, headers=headers, stream=True, timeout=600)
            if resp.status_code != 200:
                print(f"    ERROR descarga ({resp.status_code}): {resp.text[:200]}")
                return False

            chunks = []
            total  = 0
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                chunks.append(chunk)
                total += len(chunk)
                print(f"\r    Recibidos: {total / 1e6:.1f} MB", end="", flush=True)
            print()
        except Exception as e:
            print(f"\n    Conexión interrumpida: {e}")
            if intento < max_reintentos:
                espera = 30 * intento
                print(f"    Reintentando en {espera}s...")
                time.sleep(espera)
                continue
            return False

        contenido = b"".join(chunks)
        try:
            with zipfile.ZipFile(io.BytesIO(contenido)) as z:
                bandas_20m = [n for n in z.namelist() if "_20m.jp2" in n]
                if not bandas_20m:
                    bandas_20m = [n for n in z.namelist() if "R20m" in n]
                if not bandas_20m:
                    print(f"    AVISO: No se encontraron bandas 20m en el ZIP")
                    bandas_20m = z.namelist()
                for n in bandas_20m:
                    z.extract(n, S2_DIR)
                print(f"    Extraídas: {len(bandas_20m)} archivos → {safe_name}")
            return True
        except zipfile.BadZipFile:
            print(f"    ZIP inválido o descarga incompleta")
            if intento < max_reintentos:
                print(f"    Reintentando en 30s...")
                time.sleep(30)
            continue

    return False


# ─── Main ────────────────────────────────────────────────────────────────────

token = get_token()

print(f"\nBuscando productos Sentinel-2 L2A (nubosidad <{S2_CLOUD_COVER}%)...")
productos = buscar_productos(token, S2_CLOUD_COVER)
print(f"  Encontrados: {len(productos)}")

if len(productos) == 0:
    print(f"  Ampliando búsqueda a nubosidad <40%...")
    productos = buscar_productos(token, 40)
    print(f"  Encontrados (nubosidad <40%): {len(productos)}")

if len(productos) == 0:
    print("ERROR: Sin productos. Verifica el período y la región en config.py.")
    sys.exit(1)

# Seleccionar hasta N escenas por tile ordenadas por nubosidad (menor primero)
N_MAX_PER_TILE = 3   # escenas por tile — necesarias para rellenar gaps de reproyección UTM

tiles_candidatos = {}
for p in productos:
    tile = extraer_tile(p.get("Name", ""))
    cloud_val = 100.0
    for attr in p.get("Attributes", []):
        # La API CDSE puede devolver el nombre con distintas mayúsculas
        if attr.get("Name", "").lower() == "cloudcover":
            try:
                cloud_val = float(attr.get("Value", 100))
            except (TypeError, ValueError):
                pass
            break
    if tile not in tiles_candidatos:
        tiles_candidatos[tile] = []
    tiles_candidatos[tile].append({"producto": p, "cloud": cloud_val})

# Ordenar candidatos por nubosidad y tomar los N_MAX_PER_TILE mejores
tiles_vistos = {}
for tile, lista in tiles_candidatos.items():
    lista_ord = sorted(lista, key=lambda x: x["cloud"])
    tiles_vistos[tile] = lista_ord[:N_MAX_PER_TILE]

print(f"\nTiles únicos en región : {len(tiles_vistos)}")
print(f"Escenas por tile (máx): {N_MAX_PER_TILE}")
total_escenas = sum(len(v) for v in tiles_vistos.values())
print(f"Total escenas a descargar: {total_escenas}")

nuevos, existentes, errores = 0, 0, 0

# Índice: tile → lista de nombres .SAFE ya descargados con bandas 20m
def _safe_en_disco():
    if not S2_DIR.exists():
        return {}
    idx = {}
    for d in S2_DIR.iterdir():
        if d.is_dir() and d.suffix == ".SAFE" and any(d.rglob("*_20m.jp2")):
            t = extraer_tile(d.name)
            idx.setdefault(t, set()).add(d.name)
    return idx

tiles_en_disco = _safe_en_disco()

for tile, lista in sorted(tiles_vistos.items()):
    ya_descargados = tiles_en_disco.get(tile, set())
    n_ya = len(ya_descargados)

    if n_ya >= N_MAX_PER_TILE:
        print(f"  [SKIP] {tile} — {n_ya}/{N_MAX_PER_TILE} escenas ya en disco")
        existentes += n_ya
        continue

    for info in lista:
        p      = info["producto"]
        nombre = p.get("Name", tile)
        pid    = p.get("Id", "")
        cloud  = info["cloud"]

        # Saltar si este .SAFE exacto ya está descargado
        if f"{nombre}.SAFE" in ya_descargados:
            print(f"  [SKIP] {nombre} — ya existe")
            existentes += 1
            continue

        # Parar si ya alcanzamos el cupo
        if len(ya_descargados) >= N_MAX_PER_TILE:
            break

        print(f"\n  [{tile}]  nubosidad={cloud:.1f}%  escena {len(ya_descargados)+1}/{N_MAX_PER_TILE}")
        ok = descargar_producto(pid, nombre, tile)
        if ok:
            nuevos += 1
            ya_descargados.add(f"{nombre}.SAFE")
        else:
            errores += 1
            print(f"  Descarga manual: https://dataspace.copernicus.eu/browser/")

print(f"\nResumen: {nuevos} nuevos | {existentes} existentes | {errores} errores")
print(f"Directorio: {S2_DIR.resolve()}")
print("\nPróximo paso: python 11_extract_landslide_features.py")
