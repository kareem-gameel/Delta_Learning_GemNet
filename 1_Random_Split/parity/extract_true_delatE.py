import numpy as np
import lmdb
import pickle
import csv

# === Paths ===
deltaE_npz_path = "../predictions/is2re_predictions.npz"
totE_npz_path = "../predictions/tmqm_totE_id_test.npz"
deltaE_lmdb_path = "../lmdb_files/tmqm_deltaE_id_test.lmdb"
totE_lmdb_path = "../lmdb_files/tmqm_totE_id_test.lmdb"
output_csv_path = "../predictions/test_set_energy_predictions.csv"

# === Load LMDB values for sid → mol_id and energies
def load_lmdb_data(lmdb_path):
    data = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, val in cursor:
            if key != b'length':
                obj = pickle.loads(val)
                data[int(obj.sid)] = {"mol_id": obj.mol_id, "energy": obj.y_relaxed}
    return data

deltaE_data = load_lmdb_data(deltaE_lmdb_path)
totE_data = load_lmdb_data(totE_lmdb_path)

# === Load predictions
deltaE_npz = np.load(deltaE_npz_path)
predicted_deltaE = deltaE_npz["energy"].flatten()
deltaE_sids = deltaE_npz["ids"]

totE_npz = np.load(totE_npz_path)
predicted_totE = totE_npz["energy"].flatten()
totE_sids = totE_npz["ids"]

# === Write to CSV
with open(output_csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow([
        "mol_id", "xtb_energy",
        "predicted_deltaE", "xtb_plus_predicted_deltaE",
        "predicted_total_energy", "true_total_energy"
    ])

    for sid_dE, dE_pred, totE_pred in zip(deltaE_sids, predicted_deltaE, predicted_totE):
        sid = int(sid_dE)
        mol_id = deltaE_data[sid]["mol_id"]
        true_deltaE = deltaE_data[sid]["energy"]
        true_totE = totE_data[sid]["energy"]
        xtb_energy = true_totE - true_deltaE
        xtb_plus_pred = xtb_energy + dE_pred
        writer.writerow([mol_id, xtb_energy, dE_pred, xtb_plus_pred, totE_pred, true_totE])

print(f"✅ CSV saved to: {output_csv_path}")