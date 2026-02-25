import numpy as np
import lmdb, pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------------------------------
# Paths
# -----------------------------------------------------------
qm9_pred_npz_path = (
    "/Users/kareem/PycharmProjects/deltaML_Paper/4_Cross_Domain/"
    "predictions/qm9_BoE_residuals_prediced_by_tmqm-trained_GNN.npz"
)

# LMDB truth (QM9 BoE residual targets)
qm9_true_lmdb_path = (
    "/Users/kareem/PycharmProjects/deltaML_Paper/4_Cross_Domain/"
    "lmdb_files/qm9_BOE_residuals.lmdb"
    #"lmdb_files/qm9_psi4_tmqm-BoE_residuals-corrupt.lmdb"
)

# -----------------------------------------------------------
# Load predictions from NPZ
#   'energy' = predicted residuals
#   'ids'    = sids (or dataset ids) stored by the prediction pipeline
# -----------------------------------------------------------
pred_data = np.load(qm9_pred_npz_path, allow_pickle=True)
predicted_residuals_qm9 = pred_data["energy"].flatten().astype(float)
pred_ids_qm9 = pred_data["ids"]

# make sure ids are int
pred_sids = np.asarray(pred_ids_qm9, dtype=int)

print("Pred ids sample:", pred_sids[:10])
print("N predictions:", len(predicted_residuals_qm9), "\n")

# -----------------------------------------------------------
# Load true residuals from LMDB (sid -> y_relaxed)
# -----------------------------------------------------------
true_vals = {}
env = lmdb.open(qm9_true_lmdb_path, subdir=False, readonly=True, lock=False)
with env.begin() as txn:
    for k, v in txn.cursor():
        if k == b"length":
            continue
        d = pickle.loads(v)
        true_vals[int(d.sid)] = float(d.y_relaxed)
env.close()

# -----------------------------------------------------------
# Align by sid intersection (robust)
# -----------------------------------------------------------
pred_map = dict(zip(pred_sids, predicted_residuals_qm9))
common_sids = sorted(set(pred_map) & set(true_vals))

true_residuals_qm9 = np.array([true_vals[s] for s in common_sids], dtype=float)
pred_residuals_qm9 = np.array([pred_map[s] for s in common_sids], dtype=float)

print("N aligned samples:", len(common_sids), "\n")

# -----------------------------------------------------------
# Metrics on QM9 residuals
# -----------------------------------------------------------
mae_qm9 = mean_absolute_error(true_residuals_qm9, pred_residuals_qm9)
rmse_qm9 = np.sqrt(mean_squared_error(true_residuals_qm9, pred_residuals_qm9))
r2_qm9 = r2_score(true_residuals_qm9, pred_residuals_qm9)
resid_err_qm9 = true_residuals_qm9 - pred_residuals_qm9
resid_stdev_qm9 = np.std(resid_err_qm9)

q1_qm9 = np.percentile(true_residuals_qm9, 25)
q3_qm9 = np.percentile(true_residuals_qm9, 75)
iqr_qm9 = q3_qm9 - q1_qm9

nmae_qm9 = mae_qm9 / iqr_qm9
nrmse_qm9 = rmse_qm9 / iqr_qm9
nresid_stdev_qm9 = resid_stdev_qm9 / iqr_qm9

pearson_r, _ = pearsonr(true_residuals_qm9, pred_residuals_qm9)
pearson_r2 = pearson_r**2

print(f"QM9 residuals – MAE: {mae_qm9:.4f} Ha, RMSE: {rmse_qm9:.4f} Ha, R²: {r2_qm9:.4f}")
print(f"IQR: {iqr_qm9:.4f} Ha, n-MAE: {nmae_qm9:.4f}, n-RMSE: {nrmse_qm9:.4f}\n")

# -----------------------------------------------------------
# Parity plot: true QM9 residual vs predicted QM9 residual
# -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=true_residuals_qm9, y=pred_residuals_qm9, alpha=0.5, edgecolor=None)

min_val = min(true_residuals_qm9.min(), pred_residuals_qm9.min())
max_val = max(true_residuals_qm9.max(), pred_residuals_qm9.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

metrics_text_qm9 = (
    f"R² (regression): {r2_qm9:.3f}\n"
    f"Pearson r²: {pearson_r2:.3f}\n"
    f"MAE: {mae_qm9:.3f} Ha\n"
    f"RMSE: {rmse_qm9:.3f} Ha\n"
    f"Residuals Stdev: {resid_stdev_qm9:.3f} Ha"
)
ax.text(
    0.05, 0.85, metrics_text_qm9,
    transform=ax.transAxes, fontsize=13,
    bbox=dict(facecolor="white", edgecolor="black",
              boxstyle="round,pad=0.4", alpha=0.8)
)

normalized_text_qm9 = (
    f"QM9 Residual IQR: {iqr_qm9:.3f} Ha\n"
    f"n-MAE: {nmae_qm9:.3f}\n"
    f"n-RMSE: {nrmse_qm9:.3f}\n"
    f"n-Resid Stdev: {nresid_stdev_qm9:.3f}"
)
ax.text(
    0.60, 0.05, normalized_text_qm9,
    transform=ax.transAxes, fontsize=12,
    bbox=dict(facecolor="#f0f0f0", edgecolor="black",
              boxstyle="round,pad=0.4", alpha=0.9),
    color="red"
)

ax.set_xlabel("True QM9 BoE Residual (Ha)")
ax.set_ylabel("Predicted QM9 BoE Residual (Ha)")

plt.savefig("qm9_BoE_residuals_tmqm-trained_model_parity.png",
            dpi=300, bbox_inches="tight")
plt.show()