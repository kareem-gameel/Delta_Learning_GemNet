import numpy as np
import lmdb, pickle
import pandas as pd
from scipy.stats import spearmanr, kendalltau

# --- Load LMDB true values ---
def load_true_values(lmdb_path):
    true_vals = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, val in txn.cursor():
            if key != b"length":
                data = pickle.loads(val)
                true_vals[int(data.sid)] = float(data.y_relaxed)
    env.close()
    return true_vals

# --- Load predictions ---
deltaE_npz = np.load("../../predictions/deltaE_id_trained_qm9_predictions.npz")
deltaE_preds = deltaE_npz["energy"].flatten().astype(float)
deltaE_sids = deltaE_npz["ids"].astype(int)

totE_npz = np.load("../../predictions/totE_id_trained_qm9_predictions.npz")
totE_preds = totE_npz["energy"].flatten().astype(float)
totE_sids = totE_npz["ids"].astype(int)

# --- Load LMDB values ---
deltaE_true_dict = load_true_values("../../lmdb_files/qm9_psi4_deltaE.lmdb")
totE_true_dict   = load_true_values("../../lmdb_files/qm9_psi4_totE.lmdb")

# --- Build common evaluation set (intersection of ids present everywhere) ---
pred_totE_dict   = {sid: pred for sid, pred in zip(totE_sids, totE_preds)}
pred_deltaE_dict = {sid: pred for sid, pred in zip(deltaE_sids, deltaE_preds)}

common_sids = sorted(
    set(pred_totE_dict.keys())
    & set(pred_deltaE_dict.keys())
    & set(deltaE_true_dict.keys())
    & set(totE_true_dict.keys())
)

true_totE      = np.array([totE_true_dict[sid] for sid in common_sids], dtype=float)
pred_totE      = np.array([pred_totE_dict[sid] for sid in common_sids], dtype=float)

true_deltaE    = np.array([deltaE_true_dict[sid] for sid in common_sids], dtype=float)
pred_deltaE    = np.array([pred_deltaE_dict[sid] for sid in common_sids], dtype=float)

xtb_energy     = true_totE - true_deltaE
xtb_plus_delta = xtb_energy + pred_deltaE

def pearson_r2(y_true, y_pred):
    r = np.corrcoef(y_true, y_pred)[0, 1]
    return float(r * r)

def rank_metrics(y_true, y_pred):
    r2p = pearson_r2(y_true, y_pred)        # Pearson r^2 (your definition)
    rho, _ = spearmanr(y_true, y_pred)      # Spearman ρ
    tau, _ = kendalltau(y_true, y_pred)     # Kendall τ
    return r2p, float(rho), float(tau)

rows = []

# Direct ML: total energy
r2p, rho, tau = rank_metrics(true_totE, pred_totE)
rows.append(["Direct ML (Total E)", r2p, rho, tau])

# ΔML: delta energy
r2p, rho, tau = rank_metrics(true_deltaE, pred_deltaE)
rows.append(["ΔML (ΔE)", r2p, rho, tau])

# xTB baseline: implied total energy
r2p, rho, tau = rank_metrics(true_totE, xtb_energy)
rows.append(["xTB (implied Total E)", r2p, rho, tau])

# xTB + ΔML: corrected total energy
r2p, rho, tau = rank_metrics(true_totE, xtb_plus_delta)
rows.append(["xTB + ΔML (Total E)", r2p, rho, tau])

df = pd.DataFrame(rows, columns=["Model", "Pearson r²", "Spearman ρ", "Kendall τ"])
df[["Pearson r²", "Spearman ρ", "Kendall τ"]] = df[["Pearson r²", "Spearman ρ", "Kendall τ"]].round(6)

print(f"N common samples: {len(common_sids)}")
print(df.to_string(index=False))