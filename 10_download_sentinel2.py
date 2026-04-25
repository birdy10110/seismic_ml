"""
10_download_sentinel2.py
Downloads Sentinel-2 L2A images for Ecuador via CDSE OData API.
Replaces sentinelsat (which used the obsolete SciHub API, closed 2023).

Credentials: CDSE_USER / CDSE_PASSWORD in config.py
Free registration at: https://dataspace.copernicus.eu/

Downloads only 20m bands (B02, B03, B04, B8A, B11, B12) per tile
by selectively extracting from the ZIP to reduce disk usage.

Output: data/geodata/sentinel2/<PRODUCT>.SAFE/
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

# WKT bounding box Ecuador
FOOTPRINT_WKT = (
    f"POLYGON(({LON_MIN} {LAT_MIN}, {LON_MAX} {LAT_MIN}, "
    f"{LON_MAX} {LAT_MAX}, {LON_MIN} {LAT_MAX}, {LON_MIN} {LAT_MIN}))"
)

TOKEN_URL  = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
SEARCH_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({id})/$value"

print("=" * 60)
print("Sentinel-2 L2A Download — Ecuador (CDSE OData API)")
print("=" * 60)
print(f"Region      : lat [{LAT_MIN}, {LAT_MAX}]  lon [{LON_MIN}, {LON_MAX}]")
print(f"Period      : {S2_START_DATE} → {S2_END_DATE}")
print(f"Max cloud   : {S2_CLOUD_COVER}%")

if not CDSE_USER or not CDSE_PASSWORD:
    print("\nERROR: Empty credentials in config.py")
    print("  Free registration at: https://dataspace.copernicus.eu/")
    sys.exit(1)


# ─── OAuth2 authentication with automatic renewal ────────────────────────────

_token_data = {"token": None, "expires_at": 0.0}

def get_token(silent=False):
    """Gets or renews the token if it expires in less than 60s."""
    now = time.time()
    if _token_data["token"] and now < _token_data["expires_at"] - 60:
        return _token_data["token"]

    if not silent:
        print(f"\nAuthenticating as '{CDSE_USER}'...")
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
        print(f"Authentication ERROR ({resp.status_code}): {resp.text[:200]}")
        print("Check CDSE_USER / CDSE_PASSWORD in config.py")
        sys.exit(1)
    data = resp.json()
    _token_data["token"]      = data["access_token"]
    _token_data["expires_at"] = now + data.get("expires_in", 600)
    if not silent:
        print("  Authentication OK")
    return _token_data["token"]


# ─── Product search ───────────────────────────────────────────────────────────

def _six_month_windows(start_str, end_str):
    """Generates 6-month windows between start_str and end_str (YYYYMMDD)."""
    from datetime import date, timedelta
    inicio = date(int(start_str[:4]), int(start_str[4:6]), int(start_str[6:8]))
    fin    = date(int(end_str[:4]),   int(end_str[4:6]),   int(end_str[6:8]))
    cur = inicio
    while cur < fin:
        # advance 6 months
        mes_fin = cur.month + 6
        anio_fin = cur.year + (mes_fin - 1) // 12
        mes_fin  = (mes_fin - 1) % 12 + 1
        prox = date(anio_fin, mes_fin, 1) - timedelta(days=1)
        prox = min(prox, fin)
        yield cur.strftime("%Y-%m-%dT00:00:00.000Z"), prox.strftime("%Y-%m-%dT23:59:59.000Z")
        cur = prox + timedelta(days=1)


def search_window(token, max_cloud, start_iso, end_iso):
    """Searches products in a specific time window with retries."""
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
        for attempt in range(3):
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=120)
                break
            except requests.exceptions.Timeout:
                if attempt == 2:
                    print(f"    Persistent timeout — skipping window")
                    return productos
                time.sleep(10)
        if resp.status_code != 200:
            print(f"    Search ERROR ({resp.status_code}): {resp.text[:200]}")
            break
        data = resp.json()
        productos.extend(data.get("value", []))
        url    = data.get("@odata.nextLink")
        params = None
    return productos


def search_products(token, max_cloud):
    """Searches in 6-month windows to avoid timeouts with long date ranges."""
    todos = []
    for start_iso, end_iso in _six_month_windows(S2_START_DATE, S2_END_DATE):
        print(f"  Searching {start_iso[:10]} → {end_iso[:10]} ...", end=" ", flush=True)
        lote = search_window(token, max_cloud, start_iso, end_iso)
        print(f"{len(lote)} products")
        todos.extend(lote)
        time.sleep(2)  # polite pause between windows
    return todos


def extract_tile(nombre):
    m = re.search(r"_T([0-9]{2}[A-Z]{3})_", str(nombre))
    return m.group(1) if m else "UNKN"


# ─── Selective download (20m bands only) ─────────────────────────────────────

def download_product(producto_id, nombre, tile, max_retries=3):
    url      = DOWNLOAD_URL.format(id=producto_id)
    # API name already includes .SAFE — don't duplicate
    safe_name = nombre if nombre.endswith(".SAFE") else f"{nombre}.SAFE"
    safe_dir  = S2_DIR / safe_name

    for attempt in range(1, max_retries + 1):
        token   = get_token(silent=True)   # renew if about to expire
        headers = {"Authorization": f"Bearer {token}"}
        print(f"    Downloading ZIP ({nombre})... [attempt {attempt}/{max_retries}]")
        try:
            resp = requests.get(url, headers=headers, stream=True, timeout=600)
            if resp.status_code == 401:
                # Token expired despite renewal — force re-authentication
                _token_data["expires_at"] = 0.0
                token   = get_token(silent=True)
                headers = {"Authorization": f"Bearer {token}"}
                resp    = requests.get(url, headers=headers, stream=True, timeout=600)
            if resp.status_code != 200:
                print(f"    Download ERROR ({resp.status_code}): {resp.text[:200]}")
                return False

            chunks = []
            total  = 0
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                chunks.append(chunk)
                total += len(chunk)
                print(f"\r    Received: {total / 1e6:.1f} MB", end="", flush=True)
            print()
        except Exception as e:
            print(f"\n    Connection interrupted: {e}")
            if attempt < max_retries:
                wait = 30 * attempt
                print(f"    Retrying in {wait}s...")
                time.sleep(wait)
                continue
            return False

        contenido = b"".join(chunks)
        try:
            with zipfile.ZipFile(io.BytesIO(contenido)) as z:
                bandas_20m = [n for n in z.namelist() if "_20m.jp2" in n]
                if not bandas_20m:
                    bandas_20m = [n for n in z.namelist() if "R20m" in n]
                if not bandas_20m:
                    print(f"    WARNING: No 20m bands found in ZIP")
                    bandas_20m = z.namelist()
                for n in bandas_20m:
                    z.extract(n, S2_DIR)
                print(f"    Extracted: {len(bandas_20m)} files → {safe_name}")
            return True
        except zipfile.BadZipFile:
            print(f"    Invalid ZIP or incomplete download")
            if attempt < max_retries:
                print(f"    Retrying in 30s...")
                time.sleep(30)
            continue

    return False


# ─── Main ─────────────────────────────────────────────────────────────────────

token = get_token()

print(f"\nSearching Sentinel-2 L2A products (cloud cover <{S2_CLOUD_COVER}%)...")
productos = search_products(token, S2_CLOUD_COVER)
print(f"  Found: {len(productos)}")

if len(productos) == 0:
    print(f"  Expanding search to cloud cover <40%...")
    productos = search_products(token, 40)
    print(f"  Found (cloud <40%): {len(productos)}")

if len(productos) == 0:
    print("ERROR: No products found. Check period and region in config.py.")
    sys.exit(1)

# Select up to N scenes per tile sorted by cloud cover (lowest first)
N_MAX_PER_TILE = 3   # scenes per tile — needed to fill UTM reprojection gaps

tiles_candidatos = {}
for p in productos:
    tile = extract_tile(p.get("Name", ""))
    cloud_val = 100.0
    for attr in p.get("Attributes", []):
        # CDSE API may return attribute name with different casing
        if attr.get("Name", "").lower() == "cloudcover":
            try:
                cloud_val = float(attr.get("Value", 100))
            except (TypeError, ValueError):
                pass
            break
    if tile not in tiles_candidatos:
        tiles_candidatos[tile] = []
    tiles_candidatos[tile].append({"producto": p, "cloud": cloud_val})

# Sort candidates by cloud cover and take the best N_MAX_PER_TILE
tiles_vistos = {}
for tile, lista in tiles_candidatos.items():
    lista_ord = sorted(lista, key=lambda x: x["cloud"])
    tiles_vistos[tile] = lista_ord[:N_MAX_PER_TILE]

print(f"\nUnique tiles in region  : {len(tiles_vistos)}")
print(f"Scenes per tile (max)   : {N_MAX_PER_TILE}")
total_escenas = sum(len(v) for v in tiles_vistos.values())
print(f"Total scenes to download: {total_escenas}")

nuevos, existentes, errores = 0, 0, 0

# Index: tile → set of .SAFE names already on disk with 20m bands
def _safe_on_disk():
    if not S2_DIR.exists():
        return {}
    idx = {}
    for d in S2_DIR.iterdir():
        if d.is_dir() and d.suffix == ".SAFE" and any(d.rglob("*_20m.jp2")):
            t = extract_tile(d.name)
            idx.setdefault(t, set()).add(d.name)
    return idx

tiles_en_disco = _safe_on_disk()

for tile, lista in sorted(tiles_vistos.items()):
    ya_descargados = tiles_en_disco.get(tile, set())
    n_ya = len(ya_descargados)

    if n_ya >= N_MAX_PER_TILE:
        print(f"  [SKIP] {tile} — {n_ya}/{N_MAX_PER_TILE} scenes already on disk")
        existentes += n_ya
        continue

    for info in lista:
        p      = info["producto"]
        nombre = p.get("Name", tile)
        pid    = p.get("Id", "")
        cloud  = info["cloud"]

        # Skip if this exact .SAFE is already downloaded
        if f"{nombre}.SAFE" in ya_descargados:
            print(f"  [SKIP] {nombre} — already exists")
            existentes += 1
            continue

        # Stop if we already reached the quota
        if len(ya_descargados) >= N_MAX_PER_TILE:
            break

        print(f"\n  [{tile}]  cloud={cloud:.1f}%  scene {len(ya_descargados)+1}/{N_MAX_PER_TILE}")
        ok = download_product(pid, nombre, tile)
        if ok:
            nuevos += 1
            ya_descargados.add(f"{nombre}.SAFE")
        else:
            errores += 1
            print(f"  Manual download: https://dataspace.copernicus.eu/browser/")

print(f"\nSummary: {nuevos} new | {existentes} existing | {errores} errors")
print(f"Directory: {S2_DIR.resolve()}")
print("\nNext step: python 11_extract_landslide_features.py")
