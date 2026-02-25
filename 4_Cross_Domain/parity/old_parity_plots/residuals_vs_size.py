import numpy as np
import pandas as pd
import lmdb, pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
from ase.formula import Formula

# ---------- Config: paths ----------
NPZ_TOTE   = "../predictions/totE_id_trained_qm9_predictions.npz"      # unused here
NPZ_DE     = "../predictions/deltaE_id_trained_qm9_predictions.npz"
NPZ_BoE    = "../predictions/qm9_BoE_residuals_prediced_by_tmqm-trained_GNN.npz"

LMDB_TOTE  = "../lmdb_files/qm9_psi4_totE.lmdb"                        # unused here
LMDB_DE    = "../lmdb_files/qm9_psi4_deltaE.lmdb"                      # truth for xTB residuals (ΔE = DFT - xTB)
LMDB_BoE   = "../lmdb_files/qm9_psi4_tmqm-BoE_residuals.parquet.lmdb-corrupt"  # only to map sid->mol_id

CSV_xTB    = "../../Original_Data/ref-corrected_data/qm9_xtb_ref-corr.csv"  # for mol_id→formula if needed
CSV_BoE    = "../../Original_Data/qm9_psi4_ref-corr_tmqm-BoE_residuals.parquet.csv" # BoE truth & formula

OUT_PNG    = "residuals_vs_atomcount_qm9_BoE_and_xTB.png"

plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 10,
    "figure.figsize": (13, 6),
    "savefig.dpi": 300
})

def load_lmdb_sid_maps(lmdb_path):
    sid_to_molid = {}
    sid_to_y = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for k, v in txn.cursor():
            if k == b"length":
                continue
            d = pickle.loads(v)
            sid_to_molid[int(d.sid)] = str(getattr(d, "mol_id", d.sid))
            sid_to_y[int(d.sid)] = float(getattr(d, "y_relaxed"))
    return sid_to_molid, sid_to_y

def atom_count_from_formula(formula: str) -> int:
    # ASE handles Hill/formal stoichiometries robustly
    counts = Formula(formula).count()
    return int(round(sum(counts.values())))

def prepare_boe_series():
    # predictions
    p = np.load(NPZ_BoE)
    y_pred = p["energy"].flatten()
    sids   = p["ids"]

    # sid→mol_id from LMDB_BoE
    sid2mol, _ = load_lmdb_sid_maps(LMDB_BoE)
    mol = np.array([sid2mol[int(s)] for s in sids], dtype=object)

    # BoE truth + formula from CSV (column name could be 'deltaE' or 'residual_tmqm_BoE')
    df = pd.read_csv(CSV_BoE, comment="#")
    if "deltaE" in df.columns:
        resid_col = "deltaE"
    elif "residual_tmqm_BoE" in df.columns:
        resid_col = "residual_tmqm_BoE"
    else:
        raise ValueError(f"No residual column found in {CSV_BoE}")
    boe_truth = dict(zip(df["mol_id"], df[resid_col].astype(float)))
    boe_formula = dict(zip(df["mol_id"], df["formula"].astype(str)))

    y_true = np.array([boe_truth[m] for m in mol], dtype=float)
    n_atoms = np.array([atom_count_from_formula(boe_formula[m]) for m in mol], dtype=int)
    return n_atoms, y_true, y_pred

def prepare_xtb_series():
    # predictions
    p = np.load(NPZ_DE)
    y_pred = p["energy"].flatten()
    sids   = p["ids"]

    # ΔE truth & mol_id from LMDB_DE
    sid2mol, sid2y = load_lmdb_sid_maps(LMDB_DE)
    y_true = np.array([sid2y[int(s)] for s in sids], dtype=float)
    mol = np.array([sid2mol[int(s)] for s in sids], dtype=object)

    # formula source (either CSV_xTB or CSV_BoE — both have mol_id, formula)
    df = pd.read_csv(CSV_xTB, comment="#")
    mol2formula = dict(zip(df["mol_id"], df["formula"].astype(str)))
    n_atoms = np.array([atom_count_from_formula(mol2formula[m]) for m in mol], dtype=int)
    return n_atoms, y_true, y_pred

def add_scatter_with_fit(ax, x, y, label, color):
    sns.scatterplot(ax=ax, x=x, y=y, s=12, alpha=0.5, edgecolor=None, label=label, color=color)
    slope, intercept, r, p, se = linregress(x, y)
    xg = np.linspace(x.min(), x.max(), 200)
    ax.plot(xg, intercept + slope * xg, color=color, lw=2, alpha=0.9)
    return r**2  # Pearson r^2 of the fitted line (with intercept)

# Prepare data
x_boe, y_boe_true, y_boe_pred = prepare_boe_series()
x_xtb, y_xtb_true, y_xtb_pred = prepare_xtb_series()

# Plot
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=False, sharey=False)

# BoE panel
ax = axes[0]
r2_true = add_scatter_with_fit(ax, x_boe, y_boe_true, "BoE residual (true)", color="#1f77b4")
r2_pred = add_scatter_with_fit(ax, x_boe, y_boe_pred, "BoE residual (pred)", color="#ff7f0e")
ax.set_xlabel("Atom count")
ax.set_ylabel("Residual energy (Ha)")
ax.set_title("tmQM-BoE residuals vs atom count (QM9)")
ax.legend(title=f"R²: true={r2_true:.3f}, pred={r2_pred:.3f}")

# xTB panel
ax = axes[1]
r2_true = add_scatter_with_fit(ax, x_xtb, y_xtb_true, "xTB residual (true)", color="#2ca02c")
r2_pred = add_scatter_with_fit(ax, x_xtb, y_xtb_pred, "xTB residual (pred)", color="#d62728")
ax.set_xlabel("Atom count")
ax.set_ylabel("Residual energy (Ha)")
ax.set_title("xTB residuals vs atom count (QM9)")
ax.legend(title=f"R²: true={r2_true:.3f}, pred={r2_pred:.3f}")

plt.tight_layout()
plt.savefig(OUT_PNG, bbox_inches="tight")
plt.show()