import lmdb
import pickle

# === LMDB paths ===
deltaE_lmdb_path = "../lmdb_files/tmqm_deltaE_test.lmdb"
totE_lmdb_path = "../lmdb_files/tmqm_totE_test.lmdb"

# === Extract mol_ids from LMDB
def extract_mol_ids(lmdb_path):
    mol_ids = set()
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, val in cursor:
            if key != b'length':
                obj = pickle.loads(val)
                mol_ids.add(obj.mol_id)
    return mol_ids

deltaE_mol_ids = extract_mol_ids(deltaE_lmdb_path)
totE_mol_ids = extract_mol_ids(totE_lmdb_path)

# === Compare sets
intersection = deltaE_mol_ids & totE_mol_ids
only_in_deltaE = deltaE_mol_ids - totE_mol_ids
only_in_totE = totE_mol_ids - deltaE_mol_ids

print(f"Total mol_ids in deltaE test set: {len(deltaE_mol_ids)}")
print(f"Total mol_ids in totE test set:   {len(totE_mol_ids)}")
print(f"Matching mol_ids:                 {len(intersection)}")
print(f"Only in deltaE test set:          {len(only_in_deltaE)}")
print(f"Only in totE test set:            {len(only_in_totE)}")

if deltaE_mol_ids == totE_mol_ids:
    print("✅ The deltaE and totE test sets have identical mol_ids.")
else:
    print("⚠️  The deltaE and totE test sets have different mol_ids.")