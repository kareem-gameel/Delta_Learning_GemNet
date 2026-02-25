import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
deltaE_npz = np.load("../../predictions/deltaE_id_trained_qm9_predictions.npz")
deltaE_preds = deltaE_npz["energy"].flatten()
deltaE_sids = deltaE_npz["ids"]

totE_npz = np.load("../../predictions/totE_id_trained_qm9_predictions.npz")
totE_preds = totE_npz["energy"].flatten()
totE_sids = totE_npz["ids"]

# --- Load LMDB values ---
deltaE_true_dict = load_true_values("../../lmdb_files/qm9_psi4_deltaE.lmdb")
totE_true_dict = load_true_values("../../lmdb_files/qm9_psi4_totE.lmdb")


# --- Build aligned arrays ---
true_deltaE = np.array([deltaE_true_dict[int(sid)] for sid in deltaE_sids])
pred_deltaE = deltaE_preds
xtb_energy = np.array([totE_true_dict[int(sid)] - deltaE_true_dict[int(sid)] for sid in deltaE_sids])

true_totE = np.array([totE_true_dict[int(sid)] for sid in totE_sids])
pred_totE = totE_preds
xtb_plus_deltaE = xtb_energy + pred_deltaE

# --- Plotting setup ---
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.figsize": (12, 10),
    "savefig.dpi": 600
})

def plot_panel(ax, x, y, title, xlab, ylab, label_tag, show_normalized=True):
    ax.scatter(x, y, alpha=0.5, s=10, edgecolors='none')
    ax.plot([x.min(), x.max()], [x.min(), x.max()], '--', color='black', linewidth=1.5)

    mae = mean_absolute_error(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))
    r2 = r2_score(x, y)
    r = np.corrcoef(x, y)[0, 1]
    r_squared = r ** 2
    residuals = x - y
    resid_stdev = np.std(residuals)

    # IQR for normalization
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    iqr = q3 - q1
    nmae = mae / iqr
    nrmse = rmse / iqr
    nstd = resid_stdev / iqr

    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    # Panel label placed outside top-left corner
    ax.annotate(f"({label_tag})", xy=(0, 1.05), xycoords='axes fraction',
                fontsize=16, fontweight='bold', ha='left', va='bottom')

    # Raw metrics
    ax.text(
        0.05, 0.77,
        f"$R^2$: {r2:.3f}\n$r^2$: {r_squared:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nStdev: {resid_stdev:.3f} Ha",
        transform=ax.transAxes, fontsize=12,
        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9)
    )

    # Normalized metrics (optional)
    if show_normalized:
        ax.text(
            0.55, 0.05,
            f"IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Stdev: {nstd:.3f}",
            transform=ax.transAxes, fontsize=12, color="darkred",
            bbox=dict(facecolor="#f5f5f5", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.95)
        )

# === 2x2 Grid ===
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Top row (main targets with normalized metrics)
plot_panel(
    axs[0, 0],
    true_totE, pred_totE,
    "Direct ML Model",
    "True Total Energy (Ha)", "Predicted $E^t$ (Ha)",
    "a", show_normalized=True
)

plot_panel(
    axs[0, 1],
    true_deltaE, pred_deltaE,
    " $\Delta$ML Model",
    "True $\Delta E$ (Ha)", "Predicted $\Delta E$ (Ha)",
    "b", show_normalized=True
)

# Bottom row (baselines)
plot_panel(
    axs[1, 0],
    true_totE, xtb_energy,
    "Baseline Model",
    "True Total Energy(Ha)", "$E^{baseline}$ (Ha)",
    "c", show_normalized=False
)

plot_panel(
    axs[1, 1],
    true_totE, xtb_plus_deltaE,
    "Baseline+$\Delta$ML",
    "True Total Energy (Ha)", "Predicted Total Energy (Ha)",
    "d", show_normalized=False
)

plt.tight_layout()
plt.savefig("cross_domain.png", dpi=600)
plt.show()