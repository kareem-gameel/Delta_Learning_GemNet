import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ase.io import read
from scipy.stats import pearsonr
import os

# === Setup ===
sns.set(style="whitegrid", font_scale=1.4)
save_path = "extensivity_regression_neutral_fullset.png"

# === Paths ===
totE_csv = "../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
deltaE_csv = "../Original_Data/csv_files/tmqm_deltaE_qchem.csv"
xyz_path = "../../Original_Data/xyz_files/tmQM_centered_mol_id_neutral.extxyz"

# === Load ===
df_totE = pd.read_csv(totE_csv)
df_deltaE = pd.read_csv(deltaE_csv)
mol_list = read(xyz_path, ":")
molid_to_natoms = {mol.info["mol_id"]: len(mol) for mol in mol_list}

# === Prepare Data ===
df_totE["Target Value"] = df_totE["reference_corrected_energy"]
df_totE["Model"] = r"$E^{\mathrm{t}}$"
df_totE["n_atoms"] = df_totE["mol_id"].map(molid_to_natoms)

df_deltaE["Target Value"] = df_deltaE["deltaE"]
df_deltaE["Model"] = "ΔE"
df_deltaE["n_atoms"] = df_deltaE["mol_id"].map(molid_to_natoms)

combined_df = pd.concat([df_totE[["Target Value", "n_atoms", "Model"]],
                         df_deltaE[["Target Value", "n_atoms", "Model"]]])

# === Plot ===
fig, ax = plt.subplots(figsize=(7, 5))

colors = {"ΔE": "red", r"$E^{\mathrm{t}}$": "steelblue"}
for model, group in combined_df.groupby("Model"):
    r_val, _ = pearsonr(group["n_atoms"], group["Target Value"])
    label = f"{model}  (r = {r_val:.2f})"
    sns.regplot(
        data=group,
        x="n_atoms",
        y="Target Value",
        scatter_kws={"alpha": 0.4},
        line_kws={"linewidth": 2.5},
        color=colors[model],
        label=label,
        ax=ax,
        ci=None
    )

ax.set_xlabel("Number of Atoms", fontsize=14)
ax.set_ylabel("Target Value", fontsize=14)
ax.tick_params(labelsize=12)
ax.legend(fontsize=13, title="Target", title_fontsize=13, loc="upper left", frameon=True)
ax.text(-0.1, 1.05, "(b)", transform=ax.transAxes, fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig(save_path, dpi=600)
plt.show()