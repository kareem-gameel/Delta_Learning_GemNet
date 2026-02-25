import numpy as np
import lmdb
import pickle
import pandas as pd

# Define the data sets to process
datasets = {
    "test": {
        "npz_path": "../predictions/totE_ood_test_predictions.npz",
        "lmdb_path": "../lmdb_files/totE/tmqm_totE_ood.lmdb",
        "output_csv": "deltaML_data/tmqm_ood_test_deltaML.csv"
    },
    "val": {
        "npz_path": "../predictions/totE_continent_val_predictions.npz",
        "lmdb_path": "../lmdb_files/totE/tmqm_totE_id_val.lmdb",
        "output_csv": "deltaML_data/tmqm_continent_val_deltaML.csv"
    },
    "train": {
        "npz_path": "../predictions/totE_continent_train_predictions.npz",
        "lmdb_path": "../lmdb_files/totE/tmqm_totE_id_train.lmdb",
        "output_csv": "deltaML_data/tmqm_continent_train_deltaML.csv"
    }
}

for name, paths in datasets.items():
    print(f"Processing: {name}")
    npz_path = paths["npz_path"]
    lmdb_path = paths["lmdb_path"]
    output_csv = paths["output_csv"]

    # Load predictions
    data = np.load(npz_path)
    predicted_energies = data['energy'].flatten()
    predicted_sids = data['ids']

    # Load LMDB into sid -> (mol_id, true_totE)
    true_data = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                obj = pickle.loads(value)
                true_data[obj.sid] = (obj.mol_id, obj.y_relaxed)

    # Match predictions to true energies and compute deltaE
    rows = []
    for sid, pred in zip(predicted_sids, predicted_energies):
        sid_int = int(sid)
        mol_id, true = true_data[sid_int]
        deltaE = true - pred
        rows.append((mol_id, deltaE))

    # Save to CSV
    df = pd.DataFrame(rows, columns=["mol_id", "deltaE"])
    df.to_csv(output_csv, index=False)
    print(f"Saved to: {output_csv}")