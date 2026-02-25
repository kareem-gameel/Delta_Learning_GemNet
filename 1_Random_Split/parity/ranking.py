import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from scipy.stats import spearmanr, kendalltau

# --- helpers ---
def align_by_ids(ids, *series_dicts):
    ids_int = np.array([int(x) for x in ids])
    arrays = []
    for d in series_dicts:
        arrays.append(np.array([d[i] for i in ids_int]))
    return ids_int, arrays

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    r2 = r2_score(y_true, y_pred)
    rho = spearmanr(y_true, y_pred).statistic
    tau = kendalltau(y_true, y_pred).statistic
    return r2, rho, tau

# --- Build xTB on the *same id set* (robust alignment) ---
delta_ids = np.array([int(x) for x in deltaE_sids])
tot_ids   = np.array([int(x) for x in totE_sids])

# common ids for total-energy comparisons
common_ids = np.intersect1d(delta_ids, tot_ids)
common_ids.sort()

# dicts for predictions keyed by sid
pred_totE_dict   = {int(s): float(e) for s, e in zip(totE_sids,  totE_preds)}
pred_deltaE_dict = {int(s): float(e) for s, e in zip(deltaE_sids, deltaE_preds)}

# true dicts already exist: totE_true_dict, deltaE_true_dict

# aligned true/pred arrays for total energies
_, (true_totE_aligned,) = align_by_ids(common_ids, totE_true_dict)
pred_totE_aligned = np.array([pred_totE_dict[i] for i in common_ids])

# aligned true/pred arrays for delta energies
true_deltaE_aligned = np.array([deltaE_true_dict[i] for i in common_ids])
pred_deltaE_aligned = np.array([pred_deltaE_dict[i] for i in common_ids])

# xTB energy reconstructed from the two LMDBs (same ids)
xtb_energy_aligned = true_totE_aligned - true_deltaE_aligned
xtb_plus_delta_aligned = xtb_energy_aligned + pred_deltaE_aligned

# --- compute table ---
rows = []
rows.append(("Direct ML (TotalE)",)      + metrics(true_totE_aligned,  pred_totE_aligned))
rows.append(("ΔxTB (DeltaE)",)           + metrics(true_deltaE_aligned, pred_deltaE_aligned))
rows.append(("xTB baseline (TotalE)",)   + metrics(true_totE_aligned,  xtb_energy_aligned))
rows.append(("xTB + ΔxTB (TotalE)",)     + metrics(true_totE_aligned,  xtb_plus_delta_aligned))

df = pd.DataFrame(rows, columns=["Model", "R²", "Spearman ρ", "Kendall τ"])
df = df.set_index("Model").round(4)
print(df)
