import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import random

# === File Paths ===
mol_ids_path = "../predictions/aligned_mol_ids.csv"
true_deltaE_path = "../predictions/true_deltaE_molid.csv"
predicted_deltaE_path = "../predictions/predicted_deltaE_molid.csv"
xtb_csv_path = "../../Original_Data/ref-corrected_data/tmqm_xtb_ref-corr.csv"
dft_csv_path = "../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr.csv"

# === Load mol_ids ===
mol_ids = pd.read_csv(mol_ids_path)["mol_id"].tolist()

# === Load xTB and DFT reference-corrected energies ===
xtb_df = pd.read_csv(xtb_csv_path).set_index("mol_id")
dft_df = pd.read_csv(dft_csv_path).set_index("mol_id")

xtb_ref_energies = xtb_df.loc[mol_ids, "reference_corrected_energy"].values
true_dft_energies = dft_df.loc[mol_ids, "reference_corrected_energy"].values

# === Load ΔE values
true_deltaE_df = pd.read_csv(true_deltaE_path).set_index("mol_id")
predicted_deltaE_df = pd.read_csv(predicted_deltaE_path).set_index("mol_id")

true_deltaEs = true_deltaE_df.loc[mol_ids, "deltaE"].values
predicted_deltaEs = predicted_deltaE_df.loc[mol_ids, "predicted_deltaE"].values

# === Compute predictions
xtb_plus_true = xtb_ref_energies + true_deltaEs
xtb_plus_pred = xtb_ref_energies + predicted_deltaEs

# === Compute metrics
def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

metrics = {
    "xTB only": compute_metrics(true_dft_energies, xtb_ref_energies),
    "xTB + True ΔE": compute_metrics(true_dft_energies, xtb_plus_true),
    "xTB + Pred ΔE": compute_metrics(true_dft_energies, xtb_plus_pred),
}

# === Plotting
fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
titles = ["xTB only", "xTB + True ΔE", "xTB + Pred ΔE"]
predictions = [xtb_ref_energies, xtb_plus_true, xtb_plus_pred]

for ax, pred, title in zip(axs, predictions, titles):
    mae, rmse, r2 = metrics[title]
    ax.scatter(true_dft_energies, pred, alpha=0.5, s=10)
    min_val = min(true_dft_energies.min(), pred.min())
    max_val = max(true_dft_energies.max(), pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], '--', color='black')
    ax.set_title(title)
    ax.set_xlabel("True DFT Energy (Ha)")
    ax.set_ylabel("Predicted Energy (Ha)")
    ax.text(
        0.05, 0.85,
        f"R²: {r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha",
        transform=ax.transAxes,
        fontsize=11,
        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9)
    )

plt.suptitle("xTB, xTB + ΔE vs True DFT Energy (Test Set)", fontsize=16)
plt.tight_layout()
plt.savefig("xtb_and_deltaE_all_parity_plots.png", dpi=300)
plt.show()

# === Print 3 random and 3 worst-error examples
print("\n--- 3 Random Molecules ---")
random_indices = random.sample(range(len(mol_ids)), 3)
for i in random_indices:
    print(f"{mol_ids[i]} | xTB: {xtb_ref_energies[i]:.4f} | True ΔE: {true_deltaEs[i]:.4f} | Pred ΔE: {predicted_deltaEs[i]:.4f} | xTB+True: {xtb_plus_true[i]:.4f} | xTB+Pred: {xtb_plus_pred[i]:.4f} | DFT: {true_dft_energies[i]:.4f}")

print("\n--- 3 Highest Error Molecules (xTB + Pred ΔE) ---")
residuals = np.abs(xtb_plus_pred - true_dft_energies)
worst_indices = np.argsort(residuals)[-3:]
for i in worst_indices[::-1]:
    print(f"{mol_ids[i]} | xTB: {xtb_ref_energies[i]:.4f} | True ΔE: {true_deltaEs[i]:.4f} | Pred ΔE: {predicted_deltaEs[i]:.4f} | xTB+True: {xtb_plus_true[i]:.4f} | xTB+Pred: {xtb_plus_pred[i]:.4f} | DFT: {true_dft_energies[i]:.4f} | Error: {residuals[i]:.4f}")