import numpy as np
import lmdb, pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import pandas as pd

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

# ---------- Helpers ----------
def load_lmdb_fields(lmdb_path, want_totE=False):
    """
    Returns dicts keyed by sid:
      sid_to_y        -> y_relaxed (label in that LMDB)
      sid_to_molid    -> mol_id string, if present (else index as str)
    If want_totE=True, 'y_relaxed' should be total energy (for a totE LMDB).
    """
    sid_to_y, sid_to_molid = {}, {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, val in txn.cursor():
            if key == b'length':
                continue
            data = pickle.loads(val)
            sid_to_y[data.sid] = data.y_relaxed  # either ΔE or totE depending on dataset
            molid = getattr(data, "mol_id", None)
            sid_to_molid[data.sid] = molid if molid is not None else str(data.sid)
    return sid_to_y, sid_to_molid

def parity_plot(x_true, y_pred, out_png, xlabel, ylabel, title=None):
    mae = mean_absolute_error(x_true, y_pred)
    rmse = np.sqrt(mean_squared_error(x_true, y_pred))
    r2 = r2_score(x_true, y_pred)
    pr, _ = pearsonr(x_true, y_pred)
    pr2 = pr**2
    resid = x_true - y_pred
    resid_std = np.std(resid)

    q1, q3 = np.percentile(x_true, [25, 75])
    iqr = q3 - q1
    nmae = mae / iqr if iqr > 0 else np.nan
    nrmse = rmse / iqr if iqr > 0 else np.nan
    nstd = resid_std / iqr if iqr > 0 else np.nan

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(x=x_true, y=y_pred, alpha=0.5, edgecolor=None)

    lo = min(x_true.min(), y_pred.min())
    hi = max(x_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=2)

    if title:
        ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    metrics_text = (
        f"R² (regression): {r2:.3f}\n"
        f"Pearson r²: {pr2:.3f}\n"
        f"MAE: {mae:.3f} Ha\n"
        f"RMSE: {rmse:.3f} Ha\n"
        f"Residuals Stdev: {resid_std:.3f} Ha"
    )
    ax.text(0.05, 0.85, metrics_text,
            transform=ax.transAxes, fontsize=13,
            bbox=dict(facecolor="white", edgecolor="black",
                      boxstyle="round,pad=0.4", alpha=0.8))

    norm_text = (
        f"Target IQR: {iqr:.3f} Ha\n"
        f"n-MAE: {nmae:.3f}\n"
        f"n-RMSE: {nrmse:.3f}\n"
        f"n-Residuals Stdev: {nstd:.3f}"
    )
    ax.text(0.60, 0.05, norm_text,
            transform=ax.transAxes, fontsize=12,
            bbox=dict(facecolor="#f0f0f0", edgecolor="black",
                      boxstyle="round,pad=0.4", alpha=0.9),
            color="red")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---------- Case A: xTB + ΔE_pred vs true DFT ----------
# Inputs
npz_deltaE = "../predictions/deltaE_id_trained_qm9_predictions.npz"
lmdb_deltaE = "../lmdb_files/qm9_psi4_deltaE.lmdb"      # label is true ΔE = DFT - xTB
lmdb_totE   = "../lmdb_files/qm9_psi4_totE.lmdb"        # label is true DFT total energy
csv_xtb     = "../../Original_Data/ref-corrected_data/qm9_xtb_ref-corr.csv"  # xTB baseline (ref-corr)

# Load predictions (ΔE_pred) and ids
d_npz = np.load(npz_deltaE)
d_pred = d_npz["energy"].flatten()
d_sid  = d_npz["ids"]

# True maps
sid2dE, sid2mol = load_lmdb_fields(lmdb_deltaE)  # true ΔE and mol_id
sid2Etot, _     = load_lmdb_fields(lmdb_totE)    # true DFT Etot

# Build aligned arrays
true_Etot = np.array([sid2Etot[int(s)] for s in d_sid])        # ground truth DFT
true_dE   = np.array([sid2dE[int(s)] for s in d_sid])          # ground truth ΔE
mol_ids   = np.array([sid2mol[int(s)] for s in d_sid])         # mol_id per sample

# Get xTB baseline by mol_id (must match the ΔE definition)
df_xtb = pd.read_csv(csv_xtb)  # columns: mol_id, formula, energy, reference_corrected_energy
xtb_by_molid = dict(zip(df_xtb["mol_id"], df_xtb["reference_corrected_energy"]))
xTB = np.array([xtb_by_molid[m] for m in mol_ids])

# Composite prediction: xTB + ΔE_pred
Etot_pred_composite = xTB + d_pred

parity_plot(
    x_true=true_Etot,
    y_pred=Etot_pred_composite,
    out_png="parity_qm9_psi4_deltaE_composite.png",
    xlabel="True DFT Energy (Ha)",
    ylabel="Predicted DFT (xTB + ΔE_pred) (Ha)",
    title="xTB + ΔE_pred vs True DFT (QM9)"
)

# ---------- Case B: tmQM-BoE + resid_pred vs true DFT ----------
# Inputs
npz_resid = "../predictions/qm9_BoE_residuals_prediced_by_tmqm-trained_GNN.npz"
lmdb_resid = "../lmdb_files/qm9_psi4_tmqm-BoE_residuals.parquet.lmdb"  # label is residual under tmQM BoE
csv_boe = "../../Original_Data/qm9_psi4_ref-corr_tmqm-BoE_residuals.parquet.csv"  # has E_total, E_lin_tmqm_BoE, residual_tmqm_BoE

# Load predictions (resid_pred) and ids
r_npz = np.load(npz_resid)
r_pred = r_npz["energy"].flatten()
r_sid  = r_npz["ids"]

# Map sid -> mol_id and (optionally) true residual if you want to check
_, sid2mol_r = load_lmdb_fields(lmdb_resid)

# Load BoE baseline & true DFT from CSV
df_boe = pd.read_csv(csv_boe)  # mol_id, formula, E_total, E_lin_tmqm_BoE, residual_tmqm_BoE
boe_lin_by_molid = dict(zip(df_boe["mol_id"], df_boe["E_lin_tmqm_BoE"]))
Etot_true_by_molid = dict(zip(df_boe["mol_id"], df_boe["E_total"]))

mol_ids_r = np.array([sid2mol_r[int(s)] for s in r_sid])
boe_lin = np.array([boe_lin_by_molid[m] for m in mol_ids_r])
Etot_true_csv = np.array([Etot_true_by_molid[m] for m in mol_ids_r])

# Composite prediction: BoE_lin + resid_pred
Etot_pred_boe = boe_lin + r_pred

parity_plot(
    x_true=Etot_true_csv,
    y_pred=Etot_pred_boe,
    out_png="parity_qm9_psi4_tmqm-BoE_residuals_composite.png",
    xlabel="True DFT Energy (Ha)",
    ylabel="Predicted DFT (tmQM-BoE + resid_pred) (Ha)",
    title="tmQM-BoE + resid_pred vs True DFT (QM9)"
)