import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.figsize": (12, 6),
    "savefig.dpi": 300
})

def load_true_values(lmdb_path):
    true_values = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                true_values[data.sid] = data.y_relaxed
    return true_values

models = [
    {
        "name": "totE",
        "lmdb": "../lmdb_files/qm9_psi4_totE.lmdb",
        "pred": "../predictions/totE_id_trained_qm9_predictions.npz",
        "xlabel": "True Total Energy (Ha)",
        "ylabel": "Predicted Total Energy (Ha)"
    },
    {
        "name": "ΔE (xTB Residuals)",
        "lmdb": "../lmdb_files/qm9_psi4_deltaE.lmdb",
        "pred": "../predictions/deltaE_id_trained_qm9_predictions.npz",
        "xlabel": "True ΔE (Ha)",
        "ylabel": "Predicted ΔE (Ha)"
    }
]

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

for ax, model in zip(axes, models):
    preds = np.load(model["pred"])
    pred_ids = preds["ids"]
    pred_vals = preds["energy"].flatten()
    true_dict = load_true_values(model["lmdb"])

    valid_pairs = [(true_dict[int(sid)], pred) for sid, pred in zip(pred_ids, pred_vals) if int(sid) in true_dict]
    if not valid_pairs:
        continue

    true_vals, pred_vals = zip(*valid_pairs)
    true_vals = np.array(true_vals)
    pred_vals = np.array(pred_vals)

    mae = mean_absolute_error(true_vals, pred_vals)
    rmse = np.sqrt(mean_squared_error(true_vals, pred_vals))
    r2 = r2_score(true_vals, pred_vals)
    pearson_r, _ = pearsonr(true_vals, pred_vals)

    sns.scatterplot(x=true_vals, y=pred_vals, alpha=0.5, ax=ax, edgecolor=None)
    min_val = min(true_vals.min(), pred_vals.min())
    max_val = max(true_vals.max(), pred_vals.max())
    ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

    metrics_text = (
        f"R²: {r2:.3f}\n"
        f"Pearson r²: {pearson_r**2:.3f}\n"
        f"MAE: {mae:.3f} Ha\n"
        f"RMSE: {rmse:.3f} Ha"
    )
    ax.text(0.05, 0.85, metrics_text, transform=ax.transAxes, fontsize=11,
            bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))

    ax.set_title(model["name"])
    ax.set_xlabel(model["xlabel"])
    ax.set_ylabel(model["ylabel"])

plt.tight_layout()
plt.savefig("parity_plots_totE_deltaE.png", dpi=300, bbox_inches="tight")
plt.show()
