import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Plot settings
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

# === File Paths ===
predictions_npz_path = "../predictions/is2re_predictions.npz"
aligned_molids_path = "./aligned_mol_ids.csv"
dft_csv_path = "../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr.csv"
xtb_csv_path = "../../Original_Data/ref-corrected_data/tmqm_xtb_ref-corr.csv"

# === Load predictions and mol_ids ===
predictions = np.load(predictions_npz_path)
predicted_deltaEs = predictions["energy"].flatten()
sids = predictions["ids"].astype(int)

# Load mol_id mapping from aligned_mol_ids.csv
# Assumes it has a column 'mol_id' with one-to-one correspondence to sids
mol_ids_df = pd.read_csv(aligned_molids_path)
assert len(mol_ids_df) == len(predicted_deltaEs), "Mismatch between predicted ΔEs and mol_ids!"
mol_ids = mol_ids_df["mol_id"].values

# Load xTB and DFT reference-corrected energies
dft_df = pd.read_csv(dft_csv_path).set_index("mol_id")
xtb_df = pd.read_csv(xtb_csv_path).set_index("mol_id")

# Align and extract energies for mol_ids
missing_dft = [mid for mid in mol_ids if mid not in dft_df.index]
missing_xtb = [mid for mid in mol_ids if mid not in xtb_df.index]

if missing_dft or missing_xtb:
    print(f"Warning: {len(missing_dft)} mol_ids not found in DFT, {len(missing_xtb)} not found in XTB.")
    # Filter out missing entries
    valid_mask = [(mid in dft_df.index) and (mid in xtb_df.index) for mid in mol_ids]
    mol_ids = mol_ids[valid_mask]
    predicted_deltaEs = predicted_deltaEs[valid_mask]

# Final aligned energy arrays
xtb_energies = xtb_df.loc[mol_ids, "reference_corrected_energy"].values
dft_true_energies = dft_df.loc[mol_ids, "reference_corrected_energy"].values
predicted_dft_energies = xtb_energies + predicted_deltaEs

print(f"Aligned molecules: {len(mol_ids)}")

# === Metrics ===
mae = mean_absolute_error(dft_true_energies, predicted_dft_energies)
rmse = np.sqrt(mean_squared_error(dft_true_energies, predicted_dft_energies))
r2 = r2_score(dft_true_energies, predicted_dft_energies)
residual_stdev = np.std(dft_true_energies - predicted_dft_energies)

q1 = np.percentile(dft_true_energies, 25)
q3 = np.percentile(dft_true_energies, 75)
iqr = q3 - q1
nmae = mae / iqr
nrmse = rmse / iqr
nresid_std = residual_stdev / iqr

# === Plot ===
fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=dft_true_energies, y=predicted_dft_energies, alpha=0.5, edgecolor=None)

min_val = min(dft_true_energies.min(), predicted_dft_energies.min())
max_val = max(dft_true_energies.max(), predicted_dft_energies.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

residual_text = (
    f"R²: {r2:.3f}\n"
    f"MAE: {mae:.3f} Ha\n"
    f"RMSE: {rmse:.3f} Ha\n"
    f"Stdev: {residual_stdev:.3f} Ha"
)
ax.text(0.05, 0.85, residual_text, transform=ax.transAxes,
        fontsize=13, bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))

normalized_text = (
    f"IQR: {iqr:.3f} Ha\n"
    f"n-MAE: {nmae:.3f}\n"
    f"n-RMSE: {nrmse:.3f}\n"
    f"n-Stdev: {nresid_std:.3f}"
)
ax.text(0.60, 0.05, normalized_text, transform=ax.transAxes,
        fontsize=12, bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9), color="red")

ax.set_xlabel("True DFT Energy (Ha)")
ax.set_ylabel("Predicted DFT Energy (xTB + ΔE, Ha)")

plt.savefig("xtb_plus_deltaE_vs_DFT_confirmed_ids.png", dpi=300, bbox_inches="tight")
plt.show()