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

# --- Plotting ---
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.figsize": (14, 12),
    "savefig.dpi": 300
})

def plot_panel(ax, x, y, title, xlab, ylab, label_tag):
    # Scatter + identity line
    ax.scatter(x, y, alpha=0.5, s=10)
    ax.plot([x.min(), x.max()], [x.min(), x.max()], '--', color='black')

    # Raw metrics
    mae = mean_absolute_error(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))
    r2 = r2_score(x, y)
    residuals = x - y
    resid_stdev = np.std(residuals)

    # Target distribution (for normalization)
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    iqr = q3 - q1

    # Normalized
    nmae = mae / iqr
    nrmse = rmse / iqr
    nstd = resid_stdev / iqr

    # Title and labels
    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    # Panel label (a, b, c, d)
    ax.text(0.02, 0.95, f"({label_tag})", transform=ax.transAxes, fontsize=14, fontweight='bold')

    # Raw metrics box (top-left)
    ax.text(
        0.05, 0.80,
        f"R²: {r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nResiduals Stdev: {resid_stdev:.3f} Ha",
        transform=ax.transAxes, fontsize=11,
        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9)
    )

    # Normalized metrics box (bottom-right)
    ax.text(
        0.55, 0.05,
        f"Target IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Residuals Stdev: {nstd:.3f}",
        transform=ax.transAxes, fontsize=11,
        bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
        color="red"
    )

# --- Offset Correction Helper ---
def apply_offset_correction(x, y):
    residuals = x - y
    offset = np.mean(residuals)
    return y + offset, offset

# === Apply offset correction ===
xtb_energy_corr, offset_a = apply_offset_correction(true_totE, xtb_energy)
xtb_plus_deltaE_corr, offset_b = apply_offset_correction(true_totE, xtb_plus_deltaE)
pred_deltaE_corr, offset_c = apply_offset_correction(true_deltaE, pred_deltaE)
pred_totE_corr, offset_d = apply_offset_correction(true_totE, pred_totE)

# === 2x2 Grid with offset-corrected predictions ===
fig, axs = plt.subplots(2, 2)

# Top-left: ΔE vs true ΔE (no label)
plot_panel(axs[0, 0], true_deltaE, pred_deltaE_corr,
           "Predicted ΔE vs True ΔE (Offset-Corrected)", "True ΔE (Ha)", "Predicted ΔE (Ha)", label_tag="")

# Top-right: totE vs true DFT (no label)
plot_panel(axs[0, 1], true_totE, pred_totE_corr,
           "Predicted Total Energy vs True DFT (Offset-Corrected)", "True DFT Energy (Ha)", "Predicted DFT Energy (Ha)", label_tag="")

# Bottom-left: xTB + ΔE vs DFT (no label)
plot_panel(axs[1, 0], true_totE, xtb_plus_deltaE_corr,
           "xTB + Predicted ΔE vs True DFT (Offset-Corrected)", "True DFT Energy (Ha)", "Predicted DFT Energy (Ha)", label_tag="")

# Bottom-right: raw xTB vs DFT (no label)
plot_panel(axs[1, 1], true_totE, xtb_energy_corr,
           "xTB vs True DFT (Offset-Corrected)", "True DFT Energy (Ha)", "xTB Energy (Ha)", label_tag="")

plt.tight_layout()
plt.savefig("parity_2x2_lmdb_sid_offset_corrected.png", dpi=300)
plt.show()