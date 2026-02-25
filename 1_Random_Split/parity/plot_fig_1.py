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

# --- Load predictions ---
deltaE_npz = np.load("../predictions/is2re_predictions.npz")
deltaE_preds = deltaE_npz["energy"].flatten()
deltaE_sids = deltaE_npz["ids"]

totE_npz = np.load("../predictions/tmqm_totE_id_test.npz")
totE_preds = totE_npz["energy"].flatten()
totE_sids = totE_npz["ids"]

# --- Load LMDB values ---
deltaE_true_dict = load_true_values("../lmdb_files/tmqm_deltaE_id_test.lmdb")
totE_true_dict = load_true_values("../lmdb_files/tmqm_totE_id_test.lmdb")

# --- Build aligned arrays ---
true_deltaE = np.array([deltaE_true_dict[int(sid)] for sid in deltaE_sids])
pred_deltaE = deltaE_preds
xtb_energy = np.array([totE_true_dict[int(sid)] - deltaE_true_dict[int(sid)] for sid in deltaE_sids])

true_totE = np.array([totE_true_dict[int(sid)] for sid in totE_sids])
pred_totE = totE_preds
xtb_plus_deltaE = xtb_energy + pred_deltaE

# --- 3-wide parity plots: Direct ML | Baseline+ΔML | ΔML ---

plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "savefig.dpi": 300
})

def plot_panel(ax, x, y, title, xlab, ylab, label_tag):
    # Scatter and identity line spanning both axes' ranges
    ax.scatter(x, y, alpha=0.5, s=10)
    lo = min(np.min(x), np.min(y))
    hi = max(np.max(x), np.max(y))
    ax.plot([lo, hi], [lo, hi], '--', color='black')

    # Raw metrics
    mae = mean_absolute_error(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))
    r2 = r2_score(x, y)
    pearson_r2 = pearsonr(x, y)[0] ** 2
    resid = x - y
    resid_std = np.std(resid)

    # Normalization scale (IQR of target/true values)
    q1, q3 = np.percentile(x, 25), np.percentile(x, 75)
    iqr = q3 - q1
    nmae = mae / iqr
    nrmse = rmse / iqr
    nstd = resid_std / iqr

    # Titles/labels
    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    # Raw metrics box (top-left)
    ax.text(
        0.05, 0.80,
        f"R²: {r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nStdev(resid): {resid_std:.3f} Ha",
        transform=ax.transAxes, fontsize=11,
        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9)
    )

    # Normalized metrics box (bottom-right)
    ax.text(
        0.52, 0.05,
        f"Target IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Stdev: {nstd:.3f}",
        transform=ax.transAxes, fontsize=11, color="red",
        bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9)
    )

# --- Build figure in the same order as your attached plot ---
fig, axs = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)

# Left: Direct ML (Pred total vs True)
plot_panel(
    axs[0],
    true_totE, pred_totE,
    "$\mathbf{(a)} $ Direct ML Model",
    r"True Total Energy (Ha)",
    r"Predicted Total Energy (Ha)",
    ""  # label handled separately
)

# Middle: Baseline + ΔML (xTB + predicted ΔE vs True total)
plot_panel(
    axs[1],
    true_totE, xtb_plus_deltaE,
    r"$\mathbf{(b)} $ Baseline+$\Delta$ML",
    r"True Total Energy (Ha)",
    r"Predicted Total Energy (Ha)",
    ""
)

# Right: ΔML (Predicted ΔE vs True ΔE)
plot_panel(
    axs[2],
    true_deltaE, pred_deltaE,
    r"$\mathbf{(c)}$ $ \Delta$ML Model",
    r"True $\Delta E$ (Ha)",
    r"Predicted $\Delta E$ (Ha)",
    ""
)

plt.savefig("parity_three.png", dpi=300, bbox_inches="tight")
plt.show()