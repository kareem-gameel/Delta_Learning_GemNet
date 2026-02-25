import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# High-quality settings for publication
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

# Function to load true values from the LMDB file
def load_true_values(lmdb_path):
    true_values = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':  # Skip the 'length' key if it exists
                data = pickle.loads(value)
                true_values[data.sid] = data.y_relaxed
    return true_values

# Paths to the predictions and LMDB test set
predictions_npz_path = "predictions/totE/predictions_learning_eff_tmQM_and_qm9OOD_ref-corrE_1.npz"
test_lmdb_path = "lmdb_files/totE/qm9_dft_ref-corr_test.lmdb"

# Load predictions from npz file
predictions_data = np.load(predictions_npz_path)
predicted_energies = predictions_data['energy'].flatten()
predicted_ids = predictions_data['ids']

# Load true values from LMDB
true_values_dict = load_true_values(test_lmdb_path)

# Align predictions and true values by ids
true_energies = np.array([true_values_dict[int(sid)] for sid in predicted_ids])

# Print number of data points
print(f"Number of data points plotted: {len(true_energies)}")

# Compute error/residual metrics
mae = mean_absolute_error(true_energies, predicted_energies)
rmse = np.sqrt(mean_squared_error(true_energies, predicted_energies))
r2 = r2_score(true_energies, predicted_energies)
residual_stdev = np.std(true_energies - predicted_energies)

# Compute target distribution metrics
q1 = np.percentile(true_energies, 25)
q3 = np.percentile(true_energies, 75)
iqr = q3 - q1
target_stdev = np.std(true_energies)

# Compute normalized metrics
nmae = mae / iqr
nrmse = rmse / iqr
normalized_resid_stdev = residual_stdev / iqr

# Parity Plot
fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=true_energies, y=predicted_energies, alpha=0.5, edgecolor=None)

# Identity line
min_val, max_val = min(true_energies.min(), predicted_energies.min()), max(true_energies.max(), predicted_energies.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

# Residual metrics box (top-left)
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

# Normalized & target stats box (bottom-right)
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

# Labels and title
ax.set_xlabel("True Total Energy (Ha)")
ax.set_ylabel("Predicted Total Energy (Ha)")
ax.set_title("totE Prediction (Test Set)")

# Save and Show
plt.savefig("totE.png", dpi=300, bbox_inches="tight")
plt.show()
