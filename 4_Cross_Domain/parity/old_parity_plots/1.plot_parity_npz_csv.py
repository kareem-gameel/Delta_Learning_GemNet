import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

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

# Paths
pred_npz    = "../predictions/qm9_BoE_residuals_prediced_by_tmqm-trained_GNN.npz"
sid_map_csv = "../lmdb_files/sid_to_molid.csv"  # from dump_sid_to_molid.py
truth_csv   = "../../Original_Data/qm9_psi4_ref-corr_tmqm-BoE_residuals.parquet.csv"  # has residual_tmqm_BoE

# Load predictions
npz  = np.load(pred_npz)
predicted_energies = npz["energy"].flatten()
predicted_ids      = npz["ids"].astype(int)

# Load sid -> mol_id mapping
sid2mol = pd.read_csv(sid_map_csv).set_index("sid")["mol_id"].to_dict()
mol_ids = np.array([sid2mol[i] for i in predicted_ids])

# Load CSV truth residuals (tmQM-BoE)
df_truth = pd.read_csv(truth_csv, comment="#", usecols=["mol_id", "residual_tmqm_BoE"])
truth_map = dict(zip(df_truth["mol_id"].astype(str), df_truth["residual_tmqm_BoE"].astype(float)))
true_energies = np.array([truth_map[str(m)] for m in mol_ids])

# Metrics (raw)
mae = mean_absolute_error(true_energies, predicted_energies)
rmse = np.sqrt(mean_squared_error(true_energies, predicted_energies))
r2 = r2_score(true_energies, predicted_energies)

# Pearson r^2 (distinct from regression R^2)
pearson_r, _ = pearsonr(true_energies, predicted_energies)
pearson_r2 = pearson_r ** 2

residual_stdev = np.std(true_energies - predicted_energies)
q1, q3 = np.percentile(true_energies, [25, 75])
iqr = q3 - q1
nmae = mae / iqr
nrmse = rmse / iqr
normalized_resid_stdev = residual_stdev / iqr

# Plot (identical styling/text to LMDB-based script)
fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=true_energies, y=predicted_energies, alpha=0.5, edgecolor=None)

min_val = min(true_energies.min(), predicted_energies.min())
max_val = max(true_energies.max(), predicted_energies.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

metrics_text = (
    f"R² (regression): {r2:.3f}\n"
    f"Pearson r²: {pearson_r2:.3f}\n"
    f"MAE: {mae:.3f} Ha\n"
    f"RMSE: {rmse:.3f} Ha\n"
    f"Residuals Stdev: {residual_stdev:.3f} Ha"
)
ax.text(0.05, 0.85, metrics_text,
        transform=ax.transAxes, fontsize=13,
        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))

norm_text = (
    f"Target IQR: {iqr:.3f} Ha\n"
    f"n-MAE: {nmae:.3f}\n"
    f"n-RMSE: {nrmse:.3f}\n"
    f"n-Residuals Stdev: {normalized_resid_stdev:.3f}"
)
ax.text(0.60, 0.05, norm_text,
        transform=ax.transAxes, fontsize=12,
        bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
        color="red")

# Use the same axis labels and output filename as the LMDB plot
ax.set_xlabel("True ΔEnergy (Ha)")
ax.set_ylabel("Predicted ΔEnergy (Ha)")

plt.savefig("parity_qm9_psi4_tmqm-BoE_residuals.parquet.png", dpi=300, bbox_inches="tight")
plt.show()