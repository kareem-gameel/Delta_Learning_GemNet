import numpy as np
import pandas as pd
import lmdb
import pickle

# Load true values from LMDB
def load_true_values(lmdb_path):
    true_values = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                true_values[data.sid] = (data.y_relaxed, data.mol_id)
    return true_values

# Paths
predictions_npz_path = "tmqm_totE_50_test_predictions.npz"
test_lmdb_path = "tmqm_totE_50_test.lmdb"
output_csv = "test_pairwise_error.csv"

# Load data
predictions_data = np.load(predictions_npz_path)
predicted_energies = predictions_data['energy'].flatten()
predicted_ids = predictions_data['ids']

true_data = load_true_values(test_lmdb_path)

# Build records with absolute error per mol_id
records = []
for i, sid in enumerate(predicted_ids):
    sid = int(sid)
    true_energy, mol_id = true_data[sid]
    pred_energy = predicted_energies[i]
    error = pred_energy - true_energy
    abs_error = abs(error)
    records.append({
        "mol_id": mol_id,
        "true_energy": true_energy,
        "predicted_energy": pred_energy,
        "error": error,
        "abs_error": abs_error
    })

# Save to CSV
df = pd.DataFrame(records)
df.to_csv(output_csv, index=False)
print(f"✅ Saved error report with absolute errors to {output_csv}")