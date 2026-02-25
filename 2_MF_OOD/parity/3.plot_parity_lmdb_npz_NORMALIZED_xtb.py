import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load CSVs
dft_df = pd.read_csv("../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr.csv")
xtb_df = pd.read_csv("../../Original_Data/ref-corrected_data/tmqm_xtb_ref-corr.csv")
ood_df = pd.read_csv("../morgan_fingerprints/ood_mols.csv")

# Filter DFT and xTB data to only include OOD mol_ids
ood_ids = set(ood_df["mol_id"])
dft_ood = dft_df[dft_df["mol_id"].isin(ood_ids)].set_index("mol_id")
xtb_ood = xtb_df[xtb_df["mol_id"].isin(ood_ids)].set_index("mol_id")

# Align on mol_id
common_ids = dft_ood.index.intersection(xtb_ood.index)
dft_energies = dft_ood.loc[common_ids]["reference_corrected_energy"].values
xtb_energies = xtb_ood.loc[common_ids]["reference_corrected_energy"].values

# Compute metrics
mae = mean_absolute_error(dft_energies, xtb_energies)
rmse = np.sqrt(mean_squared_error(dft_energies, xtb_energies))
r2 = r2_score(dft_energies, xtb_energies)
residuals = dft_energies - xtb_energies
residual_stdev = np.std(residuals)

# Target distribution metrics
q1, q3 = np.percentile(dft_energies, [25, 75])
iqr = q3 - q1
nmae = mae / iqr
nrmse = rmse / iqr
normalized_resid_stdev = residual_stdev / iqr

# Plot
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 11,
    "figure.figsize": (8, 6),
    "savefig.dpi": 300
})

fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=dft_energies, y=xtb_energies, alpha=0.5, edgecolor=None)

# Diagonal
min_val, max_val = min(dft_energies.min(), xtb_energies.min()), max(dft_energies.max(), xtb_energies.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

# Metrics box
residual_metrics_text = (
    f"R²: {r2:.3f}\n"
    f"MAE: {mae:.3f} Ha\n"
    f"RMSE: {rmse:.3f} Ha\n"
    f"Residuals Stdev: {residual_stdev:.3f} Ha"
)
ax.text(
    0.05, 0.85, residual_metrics_text,
    transform=ax.transAxes, fontsize=13,
    bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8)
)

normalized_metrics_text = (
    f"Target IQR: {iqr:.3f} Ha\n"
    f"n-MAE: {nmae:.3f}\n"
    f"n-RMSE: {nrmse:.3f}\n"
    f"n-Residuals Stdev: {normalized_resid_stdev:.3f}"
)
ax.text(
    0.60, 0.05, normalized_metrics_text,
    transform=ax.transAxes, fontsize=12,
    bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
    color="red"
)

ax.set_xlabel("True Total Energy (Ha)")
ax.set_ylabel("xTB Predicted Energy (Ha)")

plt.savefig("xtb_vs_dft_ood_normalized.png", dpi=300, bbox_inches="tight")
plt.show()