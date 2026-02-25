import numpy as np
import lmdb
import pickle

# Load sid keys from LMDB
def get_lmdb_sids(lmdb_path):
    sids = set()
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                sids.add(data.sid)
    return sids

# Paths
lmdb_path = "../lmdb_files/tmqm_deltaE_test.lmdb"
npz_path = "../predictions/deltaE_test_predictions.npz"

# Load LMDB sids
lmdb_sids = get_lmdb_sids(lmdb_path)

# Load predicted sids from npz
npz_data = np.load(npz_path)
npz_sids = [int(x) for x in npz_data['ids']]

# Compare
npz_sid_set = set(npz_sids)
missing_in_lmdb = npz_sid_set - lmdb_sids
matched = npz_sid_set & lmdb_sids

# Report
total = len(npz_sids)
print(f"✅ Total SIDs in npz: {total}")
print(f"✅ Matched in LMDB: {len(matched)} ({len(matched)/total*100:.2f}%)")
print(f"❌ Missing in LMDB: {len(missing_in_lmdb)} ({len(missing_in_lmdb)/total*100:.2f}%)")

if missing_in_lmdb:
    print("  Example missing SIDs:", sorted(list(missing_in_lmdb))[:10])