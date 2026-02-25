import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ase.io import read
import os

# === Setup ===
save_dir = "comparison_plots"
os.makedirs(save_dir, exist_ok=True)
sns.set(style="whitegrid", font_scale=1.4)

# === Load embedding IDs ===
deltaE_ids = pd.read_parquet("deltaE_embeddings/deltaE_id_train_embeddings.parquet")["id"]
totE_ids = pd.read_parquet("totE_embeddings/totE_id_train_embeddings.parquet")["id"]

# === Load target CSVs ===
deltaE_df = pd.read_csv("../../Original_Data/csv_files/tmqm_deltaE_qchem.csv")[["mol_id", "deltaE"]]
totE_df = pd.read_csv("../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv")[["mol_id", "reference_corrected_energy"]]

# === Filter to IDs used in embeddings ===
deltaE_df = deltaE_df[deltaE_df["mol_id"].isin(deltaE_ids)].set_index("mol_id")
totE_df = totE_df[totE_df["mol_id"].isin(totE_ids)].set_index("mol_id")

# === Build mol_id → num_atoms map from extxyz ===
xyz_path = "../../Original_Data/xyz_files/tmQM_centered_mol_id_neutral.extxyz"
mol_list = read(xyz_path, ":")
molid_to_natoms = {mol.info["mol_id"]: len(mol) for mol in mol_list}

# === Map atom counts ===
deltaE_df["n_atoms"] = deltaE_df.index.map(molid_to_natoms)
totE_df["n_atoms"] = totE_df.index.map(molid_to_natoms)

# === Add labels and unify ===
deltaE_df["Model"] = "ΔE"
deltaE_df = deltaE_df.rename(columns={"deltaE": "Target Value"})

totE_df["Model"] = "totE"
totE_df = totE_df.rename(columns={"reference_corrected_energy": "Target Value"})

combined_df = pd.concat([deltaE_df, totE_df])

# === Plot with regression lines ===
plt.figure(figsize=(8, 6))
sns.lmplot(
    data=combined_df,
    x="n_atoms",
    y="Target Value",
    hue="Model",
    height=6,
    aspect=1.2,
    scatter_kws={"alpha": 0.5},
    line_kws={"linewidth": 2},
    ci=None
)
plt.xlabel("Number of Atoms")
plt.ylabel("Target Value")
plt.title("Target Value vs Number of Atoms with Best-Fit Lines")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "extensivity_regression.png"), dpi=300)
plt.close()