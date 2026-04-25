"""
12_train_isolation_forest.py
Detection of landslide candidate zones using Isolation Forest (unsupervised).

Isolation Forest assigns an anomaly score to each pixel.
Anomalous pixels = unusual combination of spectral + topographic + geodata features.

Physical signals of active landslide zones:
  · Low NDVI / high BSI → vegetation loss, exposed soil
  · High slope + irregular curvature → topographic instability
  · Low InSAR coherence → active surface movement
  · Low Vs30 + thick sediment → soft susceptible soils
  · High GPS deformation → active stress zone
  · Proximity to faults → fractured material

Input : data/geodata/landslide_features.tif  (18 bands)
Output:
  data/risk/landslide_anomaly_score.tif     — continuous score (higher = more anomalous)
  data/risk/landslide_mask.tif             — binary: 1=landslide candidate
  data/risk/landslide_model.pkl            — serialized model
  data/risk/landslide_stats.json           — detection statistics
  data/risk/landslide_feature_importance.png — permutation feature importance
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
print("Isolation Forest — Landslide Detection (18 features)")
print("=" * 60)

# ─── Load feature stack ───────────────────────────────────────────────────────
if not FEATURES_PATH.exists():
    print(f"ERROR: {FEATURES_PATH} does not exist.")
    print("Run first: python 11_extract_landslide_features.py")
    sys.exit(1)

with rasterio.open(FEATURES_PATH) as src:
    stack      = src.read().astype(np.float32)  # (n_feat, n_rows, n_cols)
    profile    = src.profile.copy()
    band_names = [src.tags(i).get("name", f"band{i}") for i in range(1, src.count + 1)]

n_feat, n_rows, n_cols = stack.shape
n_pixels = n_rows * n_cols
print(f"Features : {n_feat} bands")
for i, name in enumerate(band_names, 1):
    print(f"  {i:2d}. {name}")
print(f"Grid     : {n_rows} × {n_cols} = {n_pixels:,} pixels")


# ─── Prepare training matrix ─────────────────────────────────────────────────
X_flat = stack.reshape(n_feat, -1).T          # (n_pixels, n_feat)
valid  = ~np.any(np.isnan(X_flat), axis=1)    # pixels without NaN in any band
n_valid = int(valid.sum())
print(f"\nValid pixels (no NaN in all bands): {n_valid:,}  "
      f"({100*n_valid/n_pixels:.1f}%)")

if n_valid < 1000:
    print("WARNING: too few valid pixels — check that 11_extract_landslide_features.py "
          "generated the stack correctly.")

X_valid = X_flat[valid]


# ─── Train Isolation Forest ───────────────────────────────────────────────────
print(f"\nTraining Isolation Forest...")
print(f"  n_estimators  = {IF_N_ESTIMATORS}")
print(f"  contamination = {IF_CONTAMINATION}  ({IF_CONTAMINATION*100:.1f}% anomalies expected)")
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
print("  Training complete")


# ─── Prediction ───────────────────────────────────────────────────────────────
scores = pipe.decision_function(X_valid)  # negative = more anomalous
labels = pipe.predict(X_valid)            # 1=normal, -1=anomaly

n_anomalies = int((labels == -1).sum())
print(f"\nAnomalies detected: {n_anomalies:,}  "
      f"({100*n_anomalies/n_valid:.2f}% of valid area)")


# ─── Permutation feature importance ──────────────────────────────────────────
print("\nCalculating feature importance (permutation)...")

score_base = np.mean(scores)
importances = []

for j in range(X_valid.shape[1]):
    X_perm = X_valid.copy()
    rng = np.random.default_rng(IF_RANDOM_STATE + j)
    X_perm[:, j] = rng.permutation(X_perm[:, j])
    score_perm = np.mean(pipe.decision_function(X_perm))
    # Greater degradation (score rises → more anomalies detected) = more important
    importances.append(score_base - score_perm)

importances = np.array(importances)
order = np.argsort(importances)  # ascending → descending importance

fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#d32f2f" if v > 0 else "#1976d2" for v in importances[order]]
ax.barh(
    [band_names[i] for i in order],
    importances[order],
    color=colors,
)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Permutation importance\n(higher positive = more influential for anomaly detection)")
ax.set_title("Feature Importance — Isolation Forest Landslide Detection")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(IMPORTANCE_PNG, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Importance saved: {IMPORTANCE_PNG}")

top3_idx = np.argsort(importances)[-3:][::-1]
print("  Top 3 most important features:")
for idx in top3_idx:
    print(f"    {band_names[idx]:<22}: {importances[idx]:+.4f}")


# ─── Reconstruct 2D maps ──────────────────────────────────────────────────────
# Invert sign: high values = more anomalous (more suspicious for landslide)
anomaly_score = np.full(n_pixels, np.nan, dtype=np.float32)
anomaly_score[valid] = -scores
anomaly_score = anomaly_score.reshape(n_rows, n_cols)

mask_bin = np.zeros(n_pixels, dtype=np.uint8)
mask_bin[valid] = (labels == -1).astype(np.uint8)
mask_bin = mask_bin.reshape(n_rows, n_cols)


# ─── Save continuous score ────────────────────────────────────────────────────
score_profile = profile.copy()
score_profile.update(count=1, dtype="float32", nodata=float("nan"), compress="lzw")

with rasterio.open(SCORE_PATH, "w", **score_profile) as dst:
    dst.write(anomaly_score, 1)
    dst.update_tags(1,
        name="anomaly_score",
        description="Isolation Forest: higher value = more anomalous = landslide candidate",
    )

# ─── Save binary mask ─────────────────────────────────────────────────────────
mask_profile = profile.copy()
mask_profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")

with rasterio.open(MASK_PATH, "w", **mask_profile) as dst:
    dst.write(mask_bin, 1)
    dst.update_tags(1,
        name="landslide_mask",
        description="1=landslide candidate (IF anomaly), 0=normal",
    )

# ─── Save model ───────────────────────────────────────────────────────────────
with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipe, f)

# ─── Statistics ───────────────────────────────────────────────────────────────
stats = {
    "n_features":          n_feat,
    "feature_names":       band_names,
    "n_pixels_total":      n_pixels,
    "n_pixels_valid":      n_valid,
    "n_anomalies":         n_anomalies,
    "anomaly_fraction":    round(n_anomalies / n_valid, 6),
    "contamination":       IF_CONTAMINATION,
    "n_estimators":        IF_N_ESTIMATORS,
    "anomaly_score_mean":  round(float(np.nanmean(anomaly_score)), 4),
    "anomaly_score_std":   round(float(np.nanstd(anomaly_score)), 4),
    "anomaly_score_p95":   round(float(np.nanpercentile(anomaly_score, 95)), 4),
    "anomaly_score_max":   round(float(np.nanmax(anomaly_score)), 4),
    "feature_importance":  {band_names[i]: round(float(importances[i]), 6)
                            for i in range(n_feat)},
}
with open(STATS_PATH, "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print(f"\nGenerated files:")
print(f"  Score        : {SCORE_PATH}")
print(f"  Mask         : {MASK_PATH}")
print(f"  Model        : {MODEL_PATH}")
print(f"  Stats        : {STATS_PATH}")
print(f"  Importance   : {IMPORTANCE_PNG}")
print(f"\nMean anomaly score : {stats['anomaly_score_mean']:.4f}")
print(f"Score p95          : {stats['anomaly_score_p95']:.4f}")
print(f"\nNext step: python 13_visualize_landslides.py")
