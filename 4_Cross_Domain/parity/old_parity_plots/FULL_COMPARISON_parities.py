#!/usr/bin/env python3
import numpy as np
import pandas as pd
import lmdb, pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

# ---------- Config: paths ----------
NPZ_TOTE   = "../predictions/totE_id_trained_qm9_predictions.npz"
NPZ_DE     = "../predictions/deltaE_id_trained_qm9_predictions.npz"
NPZ_BoE    = "../predictions/qm9_BoE_residuals_prediced_by_tmqm-trained_GNN.npz"

LMDB_TOTE  = "../lmdb_files/qm9_psi4_totE.lmdb"             # single source of truth (DFT)
LMDB_DE    = "../lmdb_files/qm9_psi4_deltaE.lmdb"           # only to map sid->mol_id
LMDB_BoE   = "../lmdb_files/qm9_psi4_tmqm-BoE_residuals.parquet.lmdb-corrupt"  # only to map sid->mol_id

CSV_xTB    = "../../Original_Data/ref-corrected_data/qm9_xtb_ref-corr.csv"     # mol_id -> xTB (ref-corr)
CSV_BoE    = "../../Original_Data/qm9_psi4_ref-corr_tmqm-BoE_residuals.parquet.csv"    # mol_id -> E_lin_tmqm_BoE, E_total (unused as truth)

OUT_PNG    = "parity_qm9_three_models_same_truth.png"

# ---------- Plot style ----------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.figsize": (18, 6),
    "savefig.dpi": 300
})

# ---------- Helpers ----------
def load_sid_maps(lmdb_path):
    """Return (sid->y_relaxed, sid->mol_id). For mapping we mostly need mol_id."""
    sid_to_y, sid_to_molid = {}, {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for k, v in txn.cursor():
            if k == b"length":
                continue
            d = pickle.loads(v)
            sid_to_y[d.sid] = d.y_relaxed
            mol = getattr(d, "mol_id", None)
            sid_to_molid[d.sid] = mol if mol is not None else str(d.sid)
    return sid_to_y, sid_to_molid

def metrics_box(ax, x_true, y_pred):
    mae  = mean_absolute_error(x_true, y_pred)
    rmse = np.sqrt(mean_squared_error(x_true, y_pred))
    r2   = r2_score(x_true, y_pred)
    pr2  = pearsonr(x_true, y_pred)[0] ** 2
    resid = x_true - y_pred
    resid_std = np.std(resid)
    q1, q3 = np.percentile(x_true, [25, 75]); iqr = q3 - q1
    nmae = mae/iqr if iqr>0 else np.nan
    nrmse = rmse/iqr if iqr>0 else np.nan
    nstd = resid_std/iqr if iqr>0 else np.nan

    ax.text(0.05, 0.85,
            f"R² (regression): {r2:.3f}\n"
            f"Pearson r²: {pr2:.3f}\n"
            f"MAE: {mae:.3f} Ha\n"
            f"RMSE: {rmse:.3f} Ha\n"
            f"Residuals Stdev: {resid_std:.3f} Ha",
            transform=ax.transAxes, fontsize=11,
            bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.85))
    ax.text(0.58, 0.06,
            f"Target IQR: {iqr:.3f} Ha\n"
            f"n-MAE: {nmae:.3f}\n"
            f"n-RMSE: {nrmse:.3f}\n"
            f"n-Residuals Stdev: {nstd:.3f}",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.95),
            color="red")

def scatter_panel(ax, x_true, y_pred, title, ylabel):
    sns.scatterplot(x=x_true, y=y_pred, ax=ax, alpha=0.5, edgecolor=None, s=10)
    lo = min(x_true.min(), y_pred.min())
    hi = max(x_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=2)
    ax.set_title(title)
    ax.set_xlabel("True DFT Energy (Ha)")
    ax.set_ylabel(ylabel)
    metrics_box(ax, x_true, y_pred)

# ---------- Truth (same for all panels) ----------
sid2Etot_truth, _ = load_sid_maps(LMDB_TOTE)  # sid -> DFT (reference-corrected) used as common x-axis

# ---------- Panel 1: totE model ----------
npz_t = np.load(NPZ_TOTE)
pred_t = npz_t["energy"].flatten()
sids_t = npz_t["ids"].astype(int)

x_true_t = np.array([sid2Etot_truth[int(s)] for s in sids_t])  # same truth source
y_pred_t = pred_t                                              # model outputs are absolute E

# ---------- Panel 2: xTB + ΔE_pred ----------
npz_d = np.load(NPZ_DE)
pred_d = npz_d["energy"].flatten()
sids_d = npz_d["ids"].astype(int)

_, sid2mol_d = load_sid_maps(LMDB_DE)  # to get mol_id for xTB lookup
molids_d = np.array([sid2mol_d[int(s)] for s in sids_d])

df_xtb = pd.read_csv(CSV_xTB)  # mol_id, formula, energy, reference_corrected_energy
xtb_map = dict(zip(df_xtb["mol_id"], df_xtb["reference_corrected_energy"]))
xTB = np.array([xtb_map[m] for m in molids_d])

x_true_d = np.array([sid2Etot_truth[int(s)] for s in sids_d])  # same truth source
y_pred_d = xTB + pred_d

# ---------- Panel 3: tmQM-BoE + resid_pred ----------
npz_b = np.load(NPZ_BoE)
pred_b = npz_b["energy"].flatten()
sids_b = npz_b["ids"].astype(int)

_, sid2mol_b = load_sid_maps(LMDB_BoE)
molids_b = np.array([sid2mol_b[int(s)] for s in sids_b])

df_boe = pd.read_csv(CSV_BoE)  # mol_id, E_lin_tmqm_BoE
boe_map = dict(zip(df_boe["mol_id"], df_boe["E_lin_tmqm_BoE"]))
E_lin_boe = np.array([boe_map[m] for m in molids_b])

x_true_b = np.array([sid2Etot_truth[int(s)] for s in sids_b])  # same truth source
y_pred_b = E_lin_boe + pred_b

# ---------- Make 1x3 figure with the same truth axis source ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=False, sharey=False)

scatter_panel(axes[0], x_true_t, y_pred_t,
              title="GNN trained on totE (QM9)",
              ylabel="Predicted DFT (Ha)")

scatter_panel(axes[1], x_true_d, y_pred_d,
              title="xTB + ΔE_pred vs True DFT (QM9)",
              ylabel="Predicted DFT (xTB + ΔE_pred) (Ha)")

scatter_panel(axes[2], x_true_b, y_pred_b,
              title="tmQM-BoE + resid_pred vs True DFT (QM9)",
              ylabel="Predicted DFT (tmQM-BoE + resid_pred) (Ha)")

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Wrote {OUT_PNG}")