#!/usr/bin/env python3
# ============================================================
# Standalone parity plot + metrics:
# QM9 true BoE residuals (CSV) vs GNN-predicted BoE residuals (NPZ)
# Alignment: NPZ ids are positional indices into the CSV row order.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------
# Paths (edit if needed)
# -------------------------
TRUE_CSV = "true_qm9_BOE_regression_residuals.csv"
NPZ_PRED = (
    "/Users/kareem/PycharmProjects/deltaML_Paper/4_Cross_Domain/"
    "predictions/qm9_BoE_residuals_prediced_by_tmqm-trained_GNN.npz"
)

OUT_PNG = "qm9_BoE_residuals_tmqm-trained_model_parity.png"
ENERGY_UNIT = "Ha"

# -------------------------
# Load truth CSV
# -------------------------
true_df = pd.read_csv(TRUE_CSV)
if not {"mol_id", "formula", "deltaE"}.issubset(true_df.columns):
    raise ValueError(f"{TRUE_CSV} must contain columns: mol_id, formula, deltaE")

# -------------------------
# Load predictions NPZ
# -------------------------
pred_data = np.load(NPZ_PRED, allow_pickle=True)
if not {"energy", "ids"}.issubset(pred_data.files):
    raise ValueError(f"{NPZ_PRED} must contain keys: energy, ids")

y_pred = pred_data["energy"].reshape(-1).astype(float)
ids_raw = pred_data["ids"]
idx = np.asarray(ids_raw, dtype=int)

# -------------------------
# Align (positional indexing)
# -------------------------
if idx.min() < 0 or idx.max() >= len(true_df):
    raise IndexError(
        f"NPZ ids out of bounds for truth CSV. "
        f"ids min={idx.min()}, max={idx.max()}, len(true_df)={len(true_df)}"
    )

y_true = true_df["deltaE"].to_numpy(dtype=float)[idx]

# -------------------------
# Metrics
# -------------------------
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

resid = y_true - y_pred
resid_std = np.std(resid)

q1, q3 = np.percentile(y_true, [25, 75])
iqr = q3 - q1

nmae = mae / iqr if iqr != 0 else np.nan
nrmse = rmse / iqr if iqr != 0 else np.nan
nresid_std = resid_std / iqr if iqr != 0 else np.nan

pr, _ = pearsonr(y_true, y_pred)
pr2 = pr ** 2

print(f"N samples: {len(y_true)}")
print(f"MAE: {mae:.4f} {ENERGY_UNIT} | RMSE: {rmse:.4f} {ENERGY_UNIT} | R²: {r2:.4f} | Pearson r²: {pr2:.4f}")
print(f"IQR: {iqr:.4f} {ENERGY_UNIT} | n-MAE: {nmae:.4f} | n-RMSE: {nrmse:.4f} | n-Resid σ: {nresid_std:.4f}")

# -------------------------
# Plot
# -------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.figsize": (8, 8),
    "savefig.dpi": 300
})

fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=y_true, y=y_pred, alpha=0.5, edgecolor=None, s=10, ax=ax)

lo = min(y_true.min(), y_pred.min())
hi = max(y_true.max(), y_pred.max())
ax.plot([lo, hi], [lo, hi], "--", color="black", lw=2)

metrics_text = (
    f"R² (regression): {r2:.3f}\n"
    f"Pearson r²: {pr2:.3f}\n"
    f"MAE: {mae:.3f} {ENERGY_UNIT}\n"
    f"RMSE: {rmse:.3f} {ENERGY_UNIT}\n"
    f"Residuals Stdev: {resid_std:.3f} {ENERGY_UNIT}"
)
ax.text(
    0.05, 0.85, metrics_text,
    transform=ax.transAxes, fontsize=13,
    bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8)
)

norm_text = (
    f"QM9 Residual IQR: {iqr:.3f} {ENERGY_UNIT}\n"
    f"n-MAE: {nmae:.3f}\n"
    f"n-RMSE: {nrmse:.3f}\n"
    f"n-Resid Stdev: {nresid_std:.3f}"
)
ax.text(
    0.60, 0.05, norm_text,
    transform=ax.transAxes, fontsize=12,
    bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
    color="red"
)

ax.set_xlabel(f"True QM9 BoE Residual ({ENERGY_UNIT})")
ax.set_ylabel(f"Predicted QM9 BoE Residual ({ENERGY_UNIT})")

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
plt.show()

print(f"Wrote: {OUT_PNG}")
