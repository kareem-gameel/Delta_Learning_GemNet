import numpy as np
import pandas as pd
import os
import csv

# === File paths ===
predictions_npz_path = "../predictions/is2re_predictions.npz"
mol_ids_csv_path = "aligned_mol_ids.csv"
output_csv_path = "../predictions/predicted_deltaE_molid.csv"

# === Load predictions ===
predictions = np.load(predictions_npz_path)
predicted_deltaEs = predictions["energy"].flatten()
sids = predictions["ids"].astype(int)

# === Load mol_id mapping ===
mol_ids_df = pd.read_csv(mol_ids_csv_path)
mol_ids = mol_ids_df["mol_id"].values

# === Sanity check ===
assert len(predicted_deltaEs) == len(mol_ids), "Mismatch between predictions and mol_id list!"

# === Export to CSV ===
with open(output_csv_path, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["mol_id", "predicted_deltaE"])
    for mol_id, deltaE in zip(mol_ids, predicted_deltaEs):
        writer.writerow([mol_id, deltaE])

print(f"Saved predicted deltaE for {len(mol_ids)} molecules to {output_csv_path}")