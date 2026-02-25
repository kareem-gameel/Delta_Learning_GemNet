import lmdb
import pickle
import pandas as pd

# === Set LMDB input path and CSV output name ===
lmdb_path = "../../lmdb_files/qm9_psi4_deltaE.lmdb"
output_csv = "deltaE_test_mol_ids.csv"

# Open LMDB
env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
mol_ids = []

with env.begin() as txn:
    cursor = txn.cursor()
    for key, value in cursor:
        if key != b'length':
            data = pickle.loads(value)
            mol_ids.append(data.mol_id)

# Save to CSV
df = pd.DataFrame({"mol_id": mol_ids})
df.to_csv(output_csv, index=False)
print(f"✅ Extracted {len(mol_ids)} mol_ids and saved to '{output_csv}'")