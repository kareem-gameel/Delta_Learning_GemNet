import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

# --- Load LMDB true values ---
def load_true_values(lmdb_path):
    true_vals = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, val in cursor:
            if key != b'length':
                data = pickle.loads(val)
                true_vals[data.sid] = data.y_relaxed
    return true_vals

# === Paths ===
predictions_npz_path = "../../predictions/deltaE_id_trained_qm9_predictions.npz"
test_lmdb_path = "../../lmdb_files/qm9_psi4_deltaE.lmdb"

# --- Load predictions ---
pred_npz = np.load(predictions_npz_path)
pred_energy = pred_npz["energy"].flatten()
pred_sids = pred_npz["ids"]

# --- Load LMDB values ---
true_dict = load_true_values(test_lmdb_path)
true_energy = np.array([true_dict[int(sid)] for sid in pred_sids])

# --- Offset correction ---
def apply_offset_correction(x, y):
    residuals = x - y
    offset = np.mean(residuals)
    return y + offset, offset

pred_energy_corr, offset = apply_offset_correction(true_energy, pred_energy)

# --- Plotting ---
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.figsize": (7, 6),
    "savefig.dpi": 300
})

fig, ax = plt.subplots()

# Scatter + identity line
ax.scatter(true_energy, pred_energy_corr, alpha=0.5, s=10)
ax.plot([true_energy.min(), true_energy.max()],
        [true_energy.min(), true_energy.max()],
        '--', color='black')

# Metrics
mae = mean_absolute_error(true_energy, pred_energy_corr)
rmse = np.sqrt(mean_squared_error(true_energy, pred_energy_corr))
r2 = r2_score(true_energy, pred_energy_corr)
resid_stdev = np.std(true_energy - pred_energy_corr)
# Pearson correlation
pearson_r, _ = pearsonr(true_energy, pred_energy_corr)
pearson_r2 = pearson_r ** 2

# Target distribution (for normalization)
q1 = np.percentile(true_energy, 25)
q3 = np.percentile(true_energy, 75)
iqr = q3 - q1
nmae = mae / iqr
nrmse = rmse / iqr
nstd = resid_stdev / iqr

# Labels
ax.set_title("Predicted vs True Energy (Offset-Corrected)")
ax.set_xlabel("True Energy (Ha)")
ax.set_ylabel("Predicted Energy (Ha)")

# Metrics boxes
ax.text(
    0.05, 0.80,
    f"R² (regression): {r2:.3f}\nPearson r²: {pearson_r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nResiduals Stdev: {resid_stdev:.3f} Ha",
    transform=ax.transAxes, fontsize=11,
    bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9)
)
ax.text(
    0.55, 0.05,
    f"Target IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Residuals Stdev: {nstd:.3f}",
    transform=ax.transAxes, fontsize=11,
    bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
    color="red"
)

plt.tight_layout()
plt.savefig("parity_qm9_psi4_deltaE_offset_corrected.png", dpi=300, bbox_inches="tight")
plt.show()