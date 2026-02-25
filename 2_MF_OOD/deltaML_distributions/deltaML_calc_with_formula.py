import numpy as np
import lmdb
import pickle
import pandas as pd

# Paths
npz_path = "../predictions/totE_continent_val_predictions.npz"
lmdb_path = "../lmdb_files/totE/tmqm_totE_id_val.lmdb"
output_csv = "deltaML_data/tmqm_continent_val_deltaML.csv"

# Load predictions and sid list
data = np.load(npz_path)
predicted_energies = data['energy'].flatten()
predicted_sids = data['ids']

# Build sid -> LMDB object map
env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
sid_to_obj = {}
with env.begin() as txn:
    cursor = txn.cursor()
    for key, value in cursor:
        if key != b'length':
            obj = pickle.loads(value)
            sid_to_obj[obj.sid] = obj

# Compute deltaE and grab mol_id + formula
rows = []
for sid, pred in zip(predicted_sids, predicted_energies):
    sid_int = int(sid)

    if sid_int not in sid_to_obj:
        print(f"Warning: sid {sid_int} not found in LMDB.")
        continue

    obj = sid_to_obj[sid_int]
    mol_id = obj.mol_id
    formula = obj.formula
    true = obj.y_relaxed
    deltaE = true - pred

    rows.append((mol_id, formula, deltaE))

# Save CSV
df = pd.DataFrame(rows, columns=["mol_id", "formula", "deltaE"])
df.to_csv(output_csv, index=False)
print(f"CSV saved to {output_csv}")