import numpy as np
import pandas as pd
import lmdb, pickle

def load_sid_to_mol_id(lmdb_path):
    sid_to_mol = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                # Store mapping from sid to mol_id
                sid_to_mol[int(data.sid)] = data.mol_id
    env.close()
    return sid_to_mol

# --- Paths ---
npz_path = "qm9_tmqm-BoE_residuals_prediced_by_tmqm-trained_GNN_low_deg.npz"
lmdb_path = "../lmdb_files/qm9_psi4_tmqm-BoE_residuals_low_degree.lmdb"
csv_path = "qm9_tmqm-BoE_residuals_prediced_by_tmqm-trained_GNN_low_deg.csv"

# --- Load predictions ---
data = np.load(npz_path)
print("Keys in NPZ:", data.files)

preds = data["energy"].flatten()
ids   = data["ids"].flatten()
print(f"Loaded {len(preds)} predictions, {len(ids)} ids")

# --- Build sid → mol_id mapping ---
sid_to_mol = load_sid_to_mol_id(lmdb_path)

# --- Match predictions to mol_ids ---
mol_ids = [sid_to_mol[int(sid)] for sid in ids]

# --- Save CSV ---
df = pd.DataFrame({
    "mol_id": mol_ids,
    "sid": ids,
    "predicted_residual": preds
})
df.to_csv(csv_path, index=False)

print(f"Saved predictions with mol_ids to {csv_path}")