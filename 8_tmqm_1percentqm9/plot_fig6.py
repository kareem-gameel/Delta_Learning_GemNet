import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- high quality plotting style ---
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 11,
    "figure.figsize": (12, 6),
    "savefig.dpi": 300
})

# --- function to load true values from LMDB ---
def load_true_values(lmdb_path):
    true_vals = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, val in txn.cursor():
            if key != b'length':
                data = pickle.loads(val)
                true_vals[data.sid] = data.y_relaxed
    return true_vals

# --- model input paths ---
runs = {
    "Direct ML": {
        "pred": "predictions/totE/predictions_learning_eff_tmQM_and_qm9OOD_ref-corrE_1.npz",
        "lmdb": "lmdb_files/totE/qm9_dft_ref-corr_test.lmdb",
        "xlabel": "True Total Energy (Ha)",
        "ylabel": "Predicted Total Energy (Ha)",
        "title": "(a) Direct ML"
    },
    "ΔML": {
        "pred": "predictions/deltaE/predictions_learning_eff_tmQM_and_qm9OOD_deltaE_1.npz",
        "lmdb": "lmdb_files/deltaE/qm9_deltaE_test.lmdb",
        "xlabel": "True $\Delta$Energy (Ha)",
        "ylabel": "Predicted $\Delta$Energy (Ha)",
        "title": "(b) $\Delta$ML"
    }
}

fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=300)

for ax, (name, cfg) in zip(axes, runs.items()):
    # load predictions
    preds = np.load(cfg["pred"])
    y_pred = preds["energy"].flatten()
    ids = preds["ids"]

    # load true values
    y_true_dict = load_true_values(cfg["lmdb"])
    y_true = np.array([y_true_dict[int(i)] for i in ids])

    # --- metrics ---
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    resid_stdev = np.std(y_true - y_pred)
    q1, q3 = np.percentile(y_true, [25, 75])
    iqr = q3 - q1
    nmae, nrmse, nstdev = mae/iqr, rmse/iqr, resid_stdev/iqr

    # --- parity plot ---
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.5, ax=ax, edgecolor=None)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=1.5)

    # metrics text boxes
    text_top = f"$R^2$: {r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nStdev: {resid_stdev:.3f} Ha"
    ax.text(0.05, 0.85, text_top, transform=ax.transAxes, fontsize=11,
            bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))
    text_bot = f"IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Stdev: {nstdev:.3f}"
    ax.text(0.60, 0.05, text_bot, transform=ax.transAxes, fontsize=10, color="red",
            bbox=dict(facecolor="#f5f5f5", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9))

    ax.set_xlabel(cfg["xlabel"])
    ax.set_ylabel(cfg["ylabel"])
    ax.set_title(cfg["title"])

plt.tight_layout()
plt.savefig("parity_direct_vs_delta.png", dpi=300, bbox_inches="tight")
plt.show()