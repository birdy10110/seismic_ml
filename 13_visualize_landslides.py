"""
13_visualize_landslides.py
Mapa profesional de detección de deslizamientos — Ecuador

Diseño de 3 paneles:
  Panel 1 : Hillshade DEM + heatmap de riesgo (solo zonas de alto score son visibles)
  Panel 2 : Compuesto falso color Sentinel-2 (B8A/B11/B04) + candidatos con contorno
  Panel 3 : InSAR Sentinel-1 — velocidad LOS (mm/año) con candidatos superpuestos

Input :
  data/risk/landslide_anomaly_score.tif
  data/risk/landslide_mask.tif
  data/risk/landslide_stats.json
  data/geodata/landslide_features.tif   ← bandas S2 para compuesto RGB
  data/geodata/ecuador_dem.tif
  data/geodata/ne_countries/

Output:
  data/risk/landslide_map.png
"""

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, LightSource
from scipy.ndimage import gaussian_filter

try:
    import rasterio
    from rasterio.mask import mask as rio_mask
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    from rasterio.features import geometry_mask
    import geopandas as gpd
    from shapely.geometry import mapping
except ImportError:
    print("ERROR: pip install rasterio geopandas shapely")
    sys.exit(1)

SCORE_PATH    = Path("data/risk/landslide_anomaly_score.tif")
MASK_PATH     = Path("data/risk/landslide_mask.tif")
STATS_PATH    = Path("data/risk/landslide_stats.json")
FEATURES_PATH = Path("data/geodata/landslide_features.tif")
DEM_PATH      = Path("data/geodata/ecuador_dem.tif")
# Fuentes de límites (orden de preferencia por resolución)
GADM_ECU      = Path("data/geodata/gadm_ecuador/gadm41_ECU_0.shp")      # alta resolución
NE10M_DIR     = Path("data/geodata/ne_10m_countries")                    # vecinos 10m
BORDER_DIR    = Path("data/geodata/ne_countries")                        # fallback 110m
OUT_PNG       = Path("data/risk/landslide_map_white.png")

print("Generating landslide map...")

if not SCORE_PATH.exists():
    print(f"ERROR: {SCORE_PATH} not found. Run: python 12_train_isolation_forest.py")
    sys.exit(1)

# ─── Cargar rasters ──────────────────────────────────────────────────────────
with rasterio.open(SCORE_PATH) as src:
    score_raw     = src.read(1).astype(np.float32)
    bounds        = src.bounds
    ref_transform = src.transform
    n_rows, n_cols = src.height, src.width

extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

with rasterio.open(MASK_PATH) as src:
    mask_raw = src.read(1).astype(float)
    mask_raw[mask_raw == 255] = np.nan

stats = {}
if STATS_PATH.exists():
    with open(STATS_PATH) as f:
        stats = json.load(f)

# ─── Cargar geometrías ───────────────────────────────────────────────────────
ecuador_geom = None
neighbors    = None

# 1. GADM Ecuador — contorno nacional de alta resolución
if GADM_ECU.exists():
    try:
        ecuador_geom = gpd.read_file(GADM_ECU)
        print(f"  Ecuador boundary: GADM 4.1 (high-res)")
    except Exception as e:
        print(f"  GADM load failed: {e}")

# 2. NE 10m para países vecinos
ne10m_shp = NE10M_DIR / "ne_10m_admin_0_countries.shp"
if ne10m_shp.exists():
    try:
        world10 = gpd.read_file(ne10m_shp)
        neighbors = world10[world10["ADMIN"].str.contains("Colombia|Peru|Perú", case=False, na=False)]
        print(f"  Neighbors: Natural Earth 10m ({len(neighbors)} countries)")
    except Exception as e:
        print(f"  NE10m neighbors failed: {e}")

# 3. Fallback NE 110m si algo falla
if ecuador_geom is None and BORDER_DIR.exists():
    for shp in BORDER_DIR.rglob("*.shp"):
        try:
            gdf = gpd.read_file(shp)
            col = next((c for c in gdf.columns if c.upper() in ("NAME", "NAME_EN", "ADMIN")), None)
            if col is None:
                continue
            ec = gdf[gdf[col].str.contains("Ecuador", case=False, na=False)]
            if not ec.empty:
                ecuador_geom = ec
                if neighbors is None:
                    neighbors = gdf[gdf[col].str.contains("Colombia|Peru|Perú", case=False, na=False)]
                print("  Ecuador boundary: NE 110m (fallback)")
                break
        except Exception:
            continue


def ecuador_mask_2d():
    """Máscara booleana: True = fuera de Ecuador (océano/vecinos)."""
    if ecuador_geom is None:
        return None
    geoms = [mapping(g) for g in ecuador_geom.geometry]
    return geometry_mask(geoms, transform=ref_transform,
                         invert=False, out_shape=(n_rows, n_cols))


def clip_to_ecuador(arr, outside_val=np.nan):
    """Pone outside_val en celdas fuera de Ecuador."""
    omask = ecuador_mask_2d()
    if omask is None:
        return arr
    out = arr.copy().astype(np.float32)
    out[omask] = outside_val
    return out


# ─── Recortar score y máscara ────────────────────────────────────────────────
score = clip_to_ecuador(score_raw)
mask  = mask_raw.copy()
if ecuador_mask_2d() is not None:
    mask[ecuador_mask_2d()] = np.nan
mask[mask == 0] = 0.0
mask[mask == 1] = 1.0


# ─── Hillshade del DEM (reproyectar a 850×850) ───────────────────────────────
hillshade = None
if DEM_PATH.exists():
    print("Computing hillshade...")
    try:
        _t = from_bounds(bounds.left, bounds.bottom, bounds.right, bounds.top, n_cols, n_rows)
        dem_low = np.empty((n_rows, n_cols), dtype=np.float32)
        with rasterio.open(DEM_PATH) as src:
            reproject(source=rasterio.band(src, 1), destination=dem_low,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=_t, dst_crs="EPSG:4326",
                      resampling=Resampling.bilinear)
        dem_arr = dem_low.astype(np.float64)
        dem_arr[dem_arr < -500] = np.nan
        omask = ecuador_mask_2d()
        if omask is not None:
            dem_arr[omask] = np.nan
        dem_filled = np.where(np.isnan(dem_arr), 0.0, dem_arr)
        ls = LightSource(azdeg=315, altdeg=45)
        hs = ls.hillshade(dem_filled, vert_exag=6, dx=1000, dy=1000)
        hillshade = np.where(np.isnan(dem_arr), np.nan, hs).astype(np.float32)
        print(f"  Hillshade OK: {hillshade.shape}")
    except Exception as e:
        print(f"  Hillshade failed: {e}")


# ─── InSAR Sentinel-1: velocidad LOS y coherencia desde features TIF ─────────
insar_vel = None
insar_coh = None
if FEATURES_PATH.exists():
    try:
        with rasterio.open(FEATURES_PATH) as src:
            n_bands = src.count
            if n_bands >= 15:
                insar_coh = src.read(15).astype(np.float32)   # insar_coh_vv
            if n_bands >= 19:
                insar_vel = src.read(19).astype(np.float32)   # insar_vel_los_mm_yr
        omask = ecuador_mask_2d()
        if insar_vel is not None:
            if omask is not None:
                insar_vel[omask] = np.nan
            # Ceros son nodata (rellenados con mediana en script 11)
            # Clip a percentiles p5–p95 para mostrar variación real
            valid = insar_vel[~np.isnan(insar_vel)]
            vlo = float(np.percentile(valid, 5))
            vhi = float(np.percentile(valid, 95))
            insar_vel_display = np.clip(insar_vel, vlo, vhi)
            print(f"  InSAR vel LOS: rango display [{vlo:.1f}, {vhi:.1f}] mm/yr")
        if insar_coh is not None and omask is not None:
            insar_coh[omask] = np.nan
    except Exception as e:
        print(f"  InSAR load failed: {e}")
        insar_vel = None

# ─── Compuesto falso color S2: B8A(NIR)→R, B11(SWIR1)→G, B04(Red)→B ─────────
# Revela: vegetación=rojo intenso, suelo expuesto=blanco/crema, cicatrices=gris/blanco
s2_rgb = None
if FEATURES_PATH.exists():
    print("Building S2 false color composite (B8A/B11/B04)...")
    try:
        with rasterio.open(FEATURES_PATH) as src:
            # Bandas en el orden del stack: 4=B8A, 5=B11, 3=B04 (índice 0-based: 3,4,2)
            b8a  = src.read(4).astype(np.float32)   # NIR  → canal R
            b11  = src.read(5).astype(np.float32)   # SWIR → canal G
            b04  = src.read(3).astype(np.float32)   # Red  → canal B

        def stretch(band, p_lo=2, p_hi=98):
            lo = np.nanpercentile(band[band > 0], p_lo)
            hi = np.nanpercentile(band[band > 0], p_hi)
            s  = np.clip((band - lo) / (hi - lo + 1e-9), 0, 1)
            return s.astype(np.float32)

        r = stretch(b8a)
        g = stretch(b11)
        b = stretch(b04)

        # Combinar en RGB y leve gamma para mejorar contraste
        rgb = np.stack([r, g, b], axis=-1)
        rgb = np.power(np.clip(rgb, 0, 1), 0.75)

        # Aplicar silueta Ecuador
        omask = ecuador_mask_2d()
        if omask is not None:
            rgb[omask] = np.nan

        s2_rgb = rgb
        print(f"  S2 composite OK: {s2_rgb.shape}")
    except Exception as e:
        print(f"  S2 composite failed: {e}")


# ─── Score: solo mostrar zona de alto riesgo (percentil ≥ 60) ────────────────
# Todo lo "normal" queda transparente → el hillshade domina visualmente
p_thresh = float(np.nanpercentile(score[~np.isnan(score)], 60))
p_max    = float(np.nanpercentile(score[~np.isnan(score)], 99.5))

score_display = score.copy()
score_display[score_display < p_thresh] = np.nan   # zonas normales = transparentes

# Suavizado leve del heatmap para aspecto natural
_fill = float(np.nanmedian(score_display[~np.isnan(score_display)]))
_tmp  = np.where(np.isnan(score_display), _fill, score_display)
_smo  = gaussian_filter(_tmp.astype(np.float64), sigma=0.8)
score_display = np.where(np.isnan(score_display), np.nan, _smo).astype(np.float32)

# Paleta: crema → amarillo → naranja → rojo oscuro (escala de riesgo)
cmap_risk = LinearSegmentedColormap.from_list(
    "risk",
    ["#ffffcc", "#fed976", "#fd8d3c", "#e31a1c", "#800026"],
    N=256
)
cmap_risk.set_bad(color="none")   # NaN = completamente transparente
vmin_r = p_thresh
vmax_r = p_max

# ─── Métricas ────────────────────────────────────────────────────────────────
n_anom = stats.get("n_anomalies", int(np.nansum(mask == 1)))
frac   = stats.get("anomaly_fraction", 0) * 100
contam = stats.get("contamination", 0)
n_feat = stats.get("n_features", "?")

# ─── Figura ──────────────────────────────────────────────────────────────────
BG_MAP = "#ffffff"
fig = plt.figure(figsize=(26, 10), facecolor=BG_MAP)
fig.patch.set_facecolor(BG_MAP)

gs = fig.add_gridspec(
    1, 3,
    width_ratios=[1, 1, 1],
    wspace=0.22,
    left=0.04, right=0.975,
    top=0.855, bottom=0.065,
)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])

# Solid title background strip
from matplotlib.patches import FancyBboxPatch as _FBP
fig.add_artist(_FBP(
    (0, 0.860), 1, 0.140,
    transform=fig.transFigure, clip_on=False,
    boxstyle="square,pad=0", linewidth=0,
    facecolor="#f0f4f8", zorder=0,
))
fig.add_artist(plt.matplotlib.lines.Line2D(
    [0.0, 1.0], [1.0, 1.0],
    transform=fig.transFigure, color="#2563eb",
    linewidth=3.5, zorder=3, solid_capstyle="butt",
))
fig.add_artist(plt.matplotlib.lines.Line2D(
    [0.02, 0.98], [0.860, 0.860],
    transform=fig.transFigure,
    color="#cbd5e0", linewidth=1.0, zorder=1,
))

fig.text(
    0.5, 0.990,
    "Landslide Susceptibility Mapping — Ecuador",
    ha="center", va="top", fontsize=15, fontweight="bold",
    color="#111827", zorder=2,
)
fig.text(
    0.5, 0.963,
    f"Isolation Forest  ·  {n_feat} features  (Sentinel-2 · SRTM DEM · Sentinel-1 InSAR · GEM Faults · GPS)",
    ha="center", va="top", fontsize=9.5, color="#374151", zorder=2,
)
fig.text(
    0.5, 0.937,
    f"contamination = {contam}  ·  {n_anom:,} candidate cells  ({frac:.1f}% of valid area)  ·  "
    f"grid resolution 0.01° (~1 km)",
    ha="center", va="top", fontsize=8.5, color="#6b7280", zorder=2,
)


# ─── Helper: estilo común de ejes de mapa ────────────────────────────────────
def style_ax(ax, title, ocean_color="#c8dff0"):
    ax.set_facecolor(ocean_color)
    ax.set_xlim(bounds.left,  bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f°"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f°"))
    ax.tick_params(labelsize=10, length=4, colors="#374151")
    ax.grid(True, linewidth=0.3, color="#9eb3c8", alpha=0.5, linestyle="--", zorder=10)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#b0bec5")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=9, color="#111827")
    ax.set_xlabel("Longitude", fontsize=10, color="#374151")
    ax.set_ylabel("Latitude",  fontsize=10, color="#374151")


def draw_neighbors(ax):
    if neighbors is not None and not neighbors.empty:
        neighbors.plot(ax=ax, color="#c8d8e8", edgecolor="#90a4ae",
                       linewidth=0.5, zorder=2)


def draw_hs(ax, alpha=0.80):
    if hillshade is None:
        return
    ax.imshow(hillshade, extent=extent, origin="upper",
              cmap="gray", vmin=0.1, vmax=0.95,
              alpha=alpha, aspect="auto", interpolation="bilinear", zorder=3)


def draw_border(ax):
    if ecuador_geom is None:
        return
    # Halo exterior negro (sombra) → línea blanca fina encima
    # El GADM tiene resolución submétrica → se ven todos los accidentes costeros
    ecuador_geom.boundary.plot(
        ax=ax, color="#2d3748", linewidth=1.2, zorder=8,
        path_effects=[
            pe.Stroke(linewidth=3.5, foreground="#ffffff", alpha=0.70),
            pe.Normal(),
        ],
    )


def add_labels(ax):
    for name, x, y in [("COLOMBIA", -76.8, 1.3), ("PERU", -76.5, -5.0),
                        ("PACIFIC\nOCEAN", -81.2, -2.5)]:
        ax.text(x, y, name, fontsize=9.5, color="#4a5568", ha="center", va="center",
                fontstyle="italic",
                path_effects=[pe.Stroke(linewidth=2.5, foreground="#ffffff", alpha=0.7),
                              pe.Normal()], zorder=9)


# ── Panel 1: Hillshade + Risk Heatmap ─────────────────────────────────────────
style_ax(ax1, "Anomaly Risk Score")
draw_neighbors(ax1)
draw_hs(ax1, alpha=0.82)   # hillshade prominente como base

# Heatmap de riesgo: solo zona alta (≥ p60), completamente transparente en zona normal
im1 = ax1.imshow(
    score_display, extent=extent, origin="upper",
    cmap=cmap_risk, vmin=vmin_r, vmax=vmax_r,
    alpha=0.78, aspect="auto", interpolation="bilinear", zorder=4,
)
draw_border(ax1)
add_labels(ax1)

cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.032, pad=0.02, shrink=0.82)
cbar1.set_label("Anomaly score (top 40% shown)", fontsize=10, color="#374151")
cbar1.ax.tick_params(labelsize=9, colors="#374151")
cbar1.outline.set_edgecolor("#b0bec5")
cbar1.ax.yaxis.set_tick_params(color="#374151")

# ── Panel 2: Compuesto S2 + Candidatos ────────────────────────────────────────
style_ax(ax2, "Landslide Candidates on S2 False Color")
draw_neighbors(ax2)

if s2_rgb is not None:
    # Fondo: compuesto S2 falso color
    ax2.imshow(s2_rgb, extent=extent, origin="upper",
               aspect="auto", interpolation="bilinear", zorder=3)
    # Hillshade sutil encima para dar relieve
    draw_hs(ax2, alpha=0.30)
else:
    draw_hs(ax2, alpha=0.82)

# Candidatos: relleno rojo semi-transparente
mask_cand = np.where(mask == 1, 1.0, np.nan)
cmap_cand = mcolors.ListedColormap(["#ff2222"])
cmap_cand.set_bad(color="none")
ax2.imshow(mask_cand, extent=extent, origin="upper",
           cmap=cmap_cand, vmin=0.5, vmax=1.5,
           alpha=0.65, aspect="auto", interpolation="nearest", zorder=5)

draw_border(ax2)
add_labels(ax2)

# Leyenda compacta
patches = [
    mpatches.Patch(facecolor="#cc4444", alpha=0.8, edgecolor="#ff8888",
                   linewidth=0.6, label=f"Candidate zones\n({n_anom:,} cells · {frac:.1f}%)"),
    mpatches.Patch(facecolor="#c0392b", alpha=0.4, edgecolor="none",
                   label="S2 false color: vegetation=red\nbare soil=white, water=dark"),
]
leg = ax2.legend(handles=patches, loc="lower left", fontsize=9.5,
                 framealpha=0.92, edgecolor="#b0bec5", fancybox=False,
                 labelcolor="#111827", facecolor="#f7fafc")
leg.get_frame().set_linewidth(0.5)

# ── Panel 3: InSAR Sentinel-1 — velocidad LOS ────────────────────────────────
style_ax(ax3, "Sentinel-1 InSAR — LOS Velocity (mm/yr)")
draw_neighbors(ax3)
draw_hs(ax3, alpha=0.55)

if insar_vel is not None:
    cmap_insar = plt.get_cmap("RdBu")   # azul=negativo (subsidencia), rojo=positivo (ascenso)
    cmap_insar.set_bad(color="none")
    vabs = max(abs(vlo), abs(vhi))
    im3 = ax3.imshow(
        insar_vel_display, extent=extent, origin="upper",
        cmap=cmap_insar, vmin=-vabs, vmax=vabs,
        alpha=0.82, aspect="auto", interpolation="bilinear", zorder=4,
    )
    # Candidatos superpuestos como contorno
    ax3.imshow(mask_cand, extent=extent, origin="upper",
               cmap=mcolors.ListedColormap(["#ffff00"]),
               vmin=0.5, vmax=1.5,
               alpha=0.45, aspect="auto", interpolation="nearest", zorder=5)

    draw_border(ax3)
    add_labels(ax3)

    cbar3 = plt.colorbar(im3, ax=ax3, fraction=0.032, pad=0.02, shrink=0.82)
    cbar3.set_label("LOS velocity (mm/yr)\n← subsidence  |  uplift →", fontsize=10, color="#374151")
    cbar3.ax.tick_params(labelsize=9, colors="#374151")
    cbar3.outline.set_edgecolor("#b0bec5")

    patches_insar = [
        mpatches.Patch(color="#3b82f6", alpha=0.85, label="Subsidence / sinking"),
        mpatches.Patch(color="#ef4444", alpha=0.85, label="Uplift / rising"),
        mpatches.Patch(facecolor="#ffff00", alpha=0.5, label=f"Candidates ({n_anom:,})"),
    ]
    leg3 = ax3.legend(handles=patches_insar, loc="lower left", fontsize=9.5,
                      framealpha=0.92, edgecolor="#b0bec5", fancybox=False,
                      labelcolor="#111827", facecolor="#f7fafc")
    leg3.get_frame().set_linewidth(0.5)
else:
    draw_border(ax3)
    add_labels(ax3)
    ax3.text(0.5, 0.5, "InSAR velocity\nnot available",
             ha="center", va="center", transform=ax3.transAxes,
             fontsize=10, color="#aaaaaa")

# ─── Fuente de datos ─────────────────────────────────────────────────────────
fig.text(
    0.5, 0.01,
    "Sources: Sentinel-2 L2A (CDSE/ESA)  ·  SRTM 90m (CGIAR-CSI)  ·  "
    "Sentinel-1 InSAR (ASF HyP3)  ·  GEM Active Faults  ·  Nevada Geodetic Lab  ·  Natural Earth",
    ha="center", fontsize=8.5, color="#6b7280", style="italic",
)

# ─── Guardar ─────────────────────────────────────────────────────────────────
plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

print(f"Map saved: {OUT_PNG}")
print(f"Candidates detected: {n_anom:,}  ({frac:.1f}%)")
