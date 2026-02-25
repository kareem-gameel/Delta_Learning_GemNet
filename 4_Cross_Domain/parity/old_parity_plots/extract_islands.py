import numpy as np
import lmdb, pickle
import pandas as pd

def load_true_values(lmdb_path):
    """Return dict: sid -> (mol_id, energy)."""
    true_values = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                true_values[data.sid] = (data.mol_id, data.y_relaxed)
    return true_values

def extract_island(lmdb_path, pred_path, true_thresh, pred_thresh, out_csv):
    preds = np.load(pred_path)
    sids = preds["ids"]
    pred_vals = preds["energy"].flatten()
    true_dict = load_true_values(lmdb_path)

    rows = []
    n_true_cut = 0
    n_pred_cut = 0

    for sid, pred in zip(sids, pred_vals):
        sid = int(sid)
        if sid in true_dict:
            mol_id, true = true_dict[sid]
            if true < true_thresh:
                n_true_cut += 1
            if pred > pred_thresh:
                n_pred_cut += 1
            if true < true_thresh and pred > pred_thresh:
                rows.append({
                    "sid": sid,
                    "mol_id": mol_id,
                    "true": true,
                    "pred": pred,
                    "residual": pred - true
                })

    print(f"{out_csv}: {n_true_cut} below {true_thresh} Ha, {n_pred_cut} above {pred_thresh} Ha, {len(rows)} satisfying both")

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(out_csv, index=False)
        print(f"Saved {len(df)} entries to {out_csv}")
    else:
        print(f"No entries matched for {out_csv}")
    return df

# totE thresholds
df_totE = extract_island(
    "../../lmdb_files/qm9_psi4_totE.lmdb",
    "../predictions/totE_id_trained_qm9_predictions.npz",
    true_thresh=0.0,
    pred_thresh=1.2,
    out_csv="totE_island.csv"
)

# ΔE (xTB residuals) thresholds
df_deltaE = extract_island(
    "../../lmdb_files/qm9_psi4_deltaE.lmdb",
    "../predictions/deltaE_id_trained_qm9_predictions.npz",
    true_thresh=-0.026,
    pred_thresh=0.05,
    out_csv="deltaE_island.csv"
)