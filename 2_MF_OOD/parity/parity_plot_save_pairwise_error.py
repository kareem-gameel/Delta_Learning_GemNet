import numpy as np
import pandas as pd
import os
import lmdb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# === Plot Settings ===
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

# === Load true values and mol_ids from LMDB ===
def load_true_values(lmdb_path):
    sid_to_true_energy = {}
    sid_to_mol_id = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                sid = int(data.sid) if isinstance(data.sid, bytes) else data.sid
                mol_id = data.mol_id.decode() if isinstance(data.mol_id, bytes) else data.mol_id
                sid_to_true_energy[sid] = data.y_relaxed
                sid_to_mol_id[sid] = mol_id
    return sid_to_true_energy, sid_to_mol_id

# === Paths ===
predictions_npz_path = "../predictions/totE_ood_test_predictions.npz"
test_lmdb_path = "../lmdb_files/tmqm_totE_ood_test.lmdb"

# === Load Predictions and True Values ===
predictions_data = np.load(predictions_npz_path)
predicted_energies = predictions_data['energy'].flatten()
predicted_sids = predictions_data['ids']

# Convert predicted IDs
predicted_sids = [int(sid.decode()) if isinstance(sid, bytes) else int(sid) for sid in predicted_sids]

# Load true energies and mol_ids
true_energies_dict, sid_to_mol_id = load_true_values(test_lmdb_path)

# Align
true_energies = np.array([true_energies_dict[sid] for sid in predicted_sids])
mol_ids = [sid_to_mol_id[sid] for sid in predicted_sids]

# === Compute Error Metrics ===
mae = mean_absolute_error(true_energies, predicted_energies)
rmse = np.sqrt(mean_squared_error(true_energies, predicted_energies))
r2 = r2_score(true_energies, predicted_energies)
residual_stdev = np.std(true_energies - predicted_energies)

# === Save Absolute Errors per Molecule ===
abs_errors = np.abs(true_energies - predicted_energies)
pairwise_df = pd.DataFrame({
    "mol_id": mol_ids,
    "abs_error": abs_errors
})
pairwise_df.to_csv("totE_pairwise_error.csv", index=False)
print("✅ Saved per-molecule absolute errors to 'totE_pairwise_error.csv'.")

# === Parity Plot ===
fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=true_energies, y=predicted_energies, alpha=0.5, edgecolor=None)

# Identity line
min_val, max_val = min(true_energies.min(), predicted_energies.min()), max(true_energies.max(), predicted_energies.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

# Metrics Text Box
residual_metrics_text = (
    f"MAE: {mae:.3f} Ha\n"
    f"RMSE: {rmse:.3f} Ha\n"
    f"R²: {r2:.3f}\n"
    f"Residual Stdev: {residual_stdev:.3f} Ha"
)
ax.text(
    0.05, 0.85, residual_metrics_text,
    transform=ax.transAxes, fontsize=13,
    bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8)
)

# Labels and Title
ax.set_xlabel("True Total Energy (Ha)")
ax.set_ylabel("Predicted Total Energy (Ha)")
ax.set_title("tmQM totE Prediction (Test Set)")

# Save and Show
# plt.savefig("deltaE_ood.png", dpi=300, bbox_inches="tight")
plt.show()