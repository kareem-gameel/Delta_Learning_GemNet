import numpy as np
import lmdb
import pickle
import pandas as pd
import os

datasets = {
    "train": {
        "totE_npz": "../predictions/totE_continent_train_predictions.npz",
        "totE_lmdb": "../lmdb_files/totE/tmqm_totE_id_train.lmdb",
        "delta_npz": "../predictions/detaML_continent_train_predictions.npz",
        "delta_lmdb": "../lmdb_files/deltaML/tmqm_continent_train_deltaML.lmdb",
        "output_csv": "deltaML_data/combined_train_predictions.csv"
    },
    "val": {
        "totE_npz": "../predictions/totE_continent_val_predictions.npz",
        "totE_lmdb": "../lmdb_files/totE/tmqm_totE_id_val.lmdb",
        "delta_npz": "../predictions/detaML_continent_val_predictions.npz",
        "delta_lmdb": "../lmdb_files/deltaML/tmqm_continent_val_deltaML.lmdb",
        "output_csv": "deltaML_data/combined_val_predictions.csv"
    },
    "test": {
        "totE_npz": "../predictions/totE_ood_test_predictions.npz",
        "totE_lmdb": "../lmdb_files/totE/tmqm_totE_ood.lmdb",
        "delta_npz": "../predictions/detaML_ood_test_predictions.npz",
        "delta_lmdb": "../lmdb_files/deltaML/tmqm_ood_test_deltaML.lmdb",
        "output_csv": "deltaML_data/combined_test_predictions.csv"
    }
}

os.makedirs("deltaML_data", exist_ok=True)

for split, paths in datasets.items():
    print(f"\nProcessing: {split}")

    # Load totE predictions
    totE_npz = np.load(paths["totE_npz"])
    totE_preds = totE_npz["energy"].flatten()
    totE_sids = totE_npz["ids"].astype(int)

    # Load deltaML predictions
    delta_npz = np.load(paths["delta_npz"])
    delta_preds = delta_npz["energy"].flatten()
    delta_sids = delta_npz["ids"].astype(int)

    # Load totE LMDB: sid → (mol_id, y_relaxed)
    sid_to_molid_totE = {}
    env = lmdb.open(paths["totE_lmdb"], subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, value in txn.cursor():
            if key != b'length':
                obj = pickle.loads(value)
                sid_to_molid_totE[obj.sid] = (obj.mol_id, obj.y_relaxed)
    env.close()

    # Load deltaML LMDB: sid → mol_id
    sid_to_molid_delta = {}
    env = lmdb.open(paths["delta_lmdb"], subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, value in txn.cursor():
            if key != b'length':
                obj = pickle.loads(value)
                sid_to_molid_delta[obj.sid] = obj.mol_id
    env.close()

    # Build mol_id → predictions from each side
    molid_to_totE = {}
    for sid, pred in zip(totE_sids, totE_preds):
        if sid in sid_to_molid_totE:
            mol_id, dft = sid_to_molid_totE[sid]
            molid_to_totE[mol_id] = (pred, dft)

    molid_to_delta = {}
    for sid, pred in zip(delta_sids, delta_preds):
        if sid in sid_to_molid_delta:
            mol_id = sid_to_molid_delta[sid]
            molid_to_delta[mol_id] = pred

    # Merge by mol_id
    rows = []
    shared_mol_ids = set(molid_to_totE) & set(molid_to_delta)
    for mol_id in shared_mol_ids:
        totE, dft = molid_to_totE[mol_id]
        delta = molid_to_delta[mol_id]
        rows.append((mol_id, totE, delta, totE + delta, dft))

    df = pd.DataFrame(rows, columns=["mol_id", "totE", "deltaML", "totE_plus_deltaML", "DFT"])
    df.to_csv(paths["output_csv"], index=False)
    print(f"Saved {len(df)} rows to {paths['output_csv']}")