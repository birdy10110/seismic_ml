"""
12_train_isolation_forest.py
Detección de zonas candidatas a deslizamiento mediante Isolation Forest (no supervisado).

Isolation Forest asigna un score de anomalía a cada píxel.
Píxeles anómalos = combinación inusual de features espectrales + topográficas + geodata.

Señales físicas de zonas de deslizamiento activo:
  · NDVI bajo / BSI alto → pérdida de vegetación, suelo expuesto
  · Pendiente alta + curvatura irregular → inestabilidad topográfica
  · Baja coherencia InSAR → movimiento superficial activo
  · Vs30 bajo + sedimento grueso → suelos blandos susceptibles
  · Alta deformación GPS → zona de esfuerzo activo
  · Proximidad a fallas → material fracturado

Input : data/geodata/landslide_features.tif  (18 bandas)
Output:
  data/risk/landslide_anomaly_score.tif     — score continuo (mayor = más anómalo)
  data/risk/landslide_mask.tif             — binario: 1=candidato deslizamiento
  data/risk/landslide_model.pkl            — modelo serializado
  data/risk/landslide_stats.json           — estadísticas de la detección
  data/risk/landslide_feature_importance.png — importancia de features (permutación)
"""

import sys
import json
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline

try:
    import rasterio
except ImportError:
    print("ERROR: pip install rasterio")
    sys.exit(1)

from config import (
    IF_CONTAMINATION,
    IF_N_ESTIMATORS,
    IF_RANDOM_STATE,
)

FEATURES_PATH = Path("data/geodata/landslide_features.tif")
RISK_DIR      = Path("data/risk")
RISK_DIR.mkdir(parents=True, exist_ok=True)

SCORE_PATH    = RISK_DIR / "landslide_anomaly_score.tif"
MASK_PATH     = RISK_DIR / "landslide_mask.tif"
MODEL_PATH    = RISK_DIR / "landslide_model.pkl"
STATS_PATH    = RISK_DIR / "landslide_stats.json"
IMPORTANCE_PNG = RISK_DIR / "landslide_feature_importance.png"

print("=" * 60)
print("Isolation Forest — Detección de Deslizamientos (18 features)")
print("=" * 60)

# ─── Cargar stack de features ────────────────────────────────────────────────
if not FEATURES_PATH.exists():
    print(f"ERROR: {FEATURES_PATH} no existe.")
    print("Ejecuta primero: python 11_extract_landslide_features.py")
    sys.exit(1)

with rasterio.open(FEATURES_PATH) as src:
    stack      = src.read().astype(np.float32)  # (n_feat, n_rows, n_cols)
    profile    = src.profile.copy()
    band_names = [src.tags(i).get("name", f"band{i}") for i in range(1, src.count + 1)]

n_feat, n_rows, n_cols = stack.shape
n_pixels = n_rows * n_cols
print(f"Features  : {n_feat} bandas")
for i, name in enumerate(band_names, 1):
    print(f"  {i:2d}. {name}")
print(f"Grid      : {n_rows} × {n_cols} = {n_pixels:,} píxeles")


# ─── Preparar matriz de entrenamiento ───────────────────────────────────────
X_flat = stack.reshape(n_feat, -1).T          # (n_pixels, n_feat)
valid  = ~np.any(np.isnan(X_flat), axis=1)    # píxeles sin NaN en ninguna banda
n_valid = int(valid.sum())
print(f"\nPíxeles válidos (sin NaN en todas las bandas): {n_valid:,}  "
      f"({100*n_valid/n_pixels:.1f}%)")

if n_valid < 1000:
    print("AVISO: pocos píxeles válidos — verifica que 11_extract_landslide_features.py "
          "generó el stack correctamente.")

X_valid = X_flat[valid]


# ─── Entrenar Isolation Forest ───────────────────────────────────────────────
print(f"\nEntrenando Isolation Forest...")
print(f"  n_estimators  = {IF_N_ESTIMATORS}")
print(f"  contamination = {IF_CONTAMINATION}  ({IF_CONTAMINATION*100:.1f}% anómalos esperados)")
print(f"  random_state  = {IF_RANDOM_STATE}")

pipe = Pipeline([
    ("scaler",  RobustScaler()),
    ("iforest", IsolationForest(
        n_estimators  = IF_N_ESTIMATORS,
        contamination = IF_CONTAMINATION,
        random_state  = IF_RANDOM_STATE,
        n_jobs        = -1,
    )),
])
pipe.fit(X_valid)
print("  Entrenamiento completado")


# ─── Predicción ──────────────────────────────────────────────────────────────
scores = pipe.decision_function(X_valid)  # negativo = más anómalo
labels = pipe.predict(X_valid)            # 1=normal, -1=anomalía

n_anomalias = int((labels == -1).sum())
print(f"\nAnomalías detectadas: {n_anomalias:,}  "
      f"({100*n_anomalias/n_valid:.2f}% del área válida)")


# ─── Importancia de features por permutación ─────────────────────────────────
# Calcula cuánto sube el score medio cuando se permuta cada feature
print("\nCalculando importancia de features (permutación)...")

score_base = np.mean(scores)
importancias = []

for j in range(X_valid.shape[1]):
    X_perm = X_valid.copy()
    rng = np.random.default_rng(IF_RANDOM_STATE + j)
    X_perm[:, j] = rng.permutation(X_perm[:, j])
    score_perm = np.mean(pipe.decision_function(X_perm))
    # Mayor degradación (score sube → más anomalías detectadas) = más importante
    importancias.append(score_base - score_perm)

importancias = np.array(importancias)
orden = np.argsort(importancias)  # menor → mayor importancia

fig, ax = plt.subplots(figsize=(10, 7))
colores = ["#d32f2f" if v > 0 else "#1976d2" for v in importancias[orden]]
ax.barh(
    [band_names[i] for i in orden],
    importancias[orden],
    color=colores,
)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Permutation importance\n(higher positive = more influential for anomaly detection)")
ax.set_title("Feature Importance — Isolation Forest Landslide Detection")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(IMPORTANCE_PNG, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Importancia guardada: {IMPORTANCE_PNG}")

top3_idx = np.argsort(importancias)[-3:][::-1]
print("  Top 3 features más importantes:")
for idx in top3_idx:
    print(f"    {band_names[idx]:<22}: {importancias[idx]:+.4f}")


# ─── Reconstruir mapas 2D ────────────────────────────────────────────────────
# Invertir signo: valores altos = más anómalo (más sospechoso de deslizamiento)
anomaly_score = np.full(n_pixels, np.nan, dtype=np.float32)
anomaly_score[valid] = -scores
anomaly_score = anomaly_score.reshape(n_rows, n_cols)

mask_bin = np.zeros(n_pixels, dtype=np.uint8)
mask_bin[valid] = (labels == -1).astype(np.uint8)
mask_bin = mask_bin.reshape(n_rows, n_cols)


# ─── Guardar score continuo ──────────────────────────────────────────────────
score_profile = profile.copy()
score_profile.update(count=1, dtype="float32", nodata=float("nan"), compress="lzw")

with rasterio.open(SCORE_PATH, "w", **score_profile) as dst:
    dst.write(anomaly_score, 1)
    dst.update_tags(1,
        name="anomaly_score",
        description="Isolation Forest: mayor valor = más anómalo = candidato deslizamiento",
    )

# ─── Guardar máscara binaria ─────────────────────────────────────────────────
mask_profile = profile.copy()
mask_profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")

with rasterio.open(MASK_PATH, "w", **mask_profile) as dst:
    dst.write(mask_bin, 1)
    dst.update_tags(1,
        name="landslide_mask",
        description="1=candidato deslizamiento (anomalía IF), 0=normal",
    )

# ─── Guardar modelo ──────────────────────────────────────────────────────────
with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipe, f)

# ─── Estadísticas ────────────────────────────────────────────────────────────
stats = {
    "n_features":          n_feat,
    "feature_names":       band_names,
    "n_pixels_total":      n_pixels,
    "n_pixels_valid":      n_valid,
    "n_anomalies":         n_anomalias,
    "anomaly_fraction":    round(n_anomalias / n_valid, 6),
    "contamination":       IF_CONTAMINATION,
    "n_estimators":        IF_N_ESTIMATORS,
    "anomaly_score_mean":  round(float(np.nanmean(anomaly_score)), 4),
    "anomaly_score_std":   round(float(np.nanstd(anomaly_score)), 4),
    "anomaly_score_p95":   round(float(np.nanpercentile(anomaly_score, 95)), 4),
    "anomaly_score_max":   round(float(np.nanmax(anomaly_score)), 4),
    "feature_importance":  {band_names[i]: round(float(importancias[i]), 6)
                            for i in range(n_feat)},
}
with open(STATS_PATH, "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print(f"\nArchivos generados:")
print(f"  Score        : {SCORE_PATH}")
print(f"  Máscara      : {MASK_PATH}")
print(f"  Modelo       : {MODEL_PATH}")
print(f"  Stats        : {STATS_PATH}")
print(f"  Importancia  : {IMPORTANCE_PNG}")
print(f"\nScore medio de anomalía : {stats['anomaly_score_mean']:.4f}")
print(f"Score p95               : {stats['anomaly_score_p95']:.4f}")
print(f"\nPróximo paso: python 13_visualize_landslides.py")
