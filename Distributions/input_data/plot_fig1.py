import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ase.io import read
from scipy.stats import skew
import os

# === Setup ===
sns.set(style="whitegrid", font_scale=1.4)
save_path = "Figure1_combined.pdf"

# === Paths ===
totE_csv = "../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
deltaE_csv = "../Original_Data/csv_files/tmqm_deltaE_qchem.csv"
xyz_path = "../../Original_Data/xyz_files/tmQM_centered_mol_id_neutral.extxyz"

# === Load ===
df_totE = pd.read_csv(totE_csv)
df_deltaE = pd.read_csv(deltaE_csv)
mol_list = read(xyz_path, ":")
molid_to_natoms = {mol.info["mol_id"]: len(mol) for mol in mol_list}

# === Histogram data ===
totE = df_totE["reference_corrected_energy"].values
deltaE = df_deltaE["deltaE"].values
totE_pmin, totE_pmax = np.percentile(totE, [1, 99])
deltaE_pmin, deltaE_pmax = np.percentile(deltaE, [1, 99])
totE_plot = totE[(totE >= totE_pmin) & (totE <= totE_pmax)]
deltaE_plot = deltaE[(deltaE >= deltaE_pmin) & (deltaE <= deltaE_pmax)]

# === Regression data ===
df_totE["Target Value"] = df_totE["reference_corrected_energy"]
df_totE["Model"] = r"$E^{\mathrm{t}}$"
df_totE["n_atoms"] = df_totE["mol_id"].map(molid_to_natoms)

df_deltaE["Target Value"] = df_deltaE["deltaE"]
df_deltaE["Model"] = "ΔE"
df_deltaE["n_atoms"] = df_deltaE["mol_id"].map(molid_to_natoms)

combined_df = pd.concat([df_totE[["Target Value", "n_atoms", "Model"]],
                         df_deltaE[["Target Value", "n_atoms", "Model"]]])

# === Plot ===
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 10), sharex=False)

# (a) Histogram
sns.histplot(totE_plot, bins=120, color="steelblue", stat="density", kde=True, label=r"$E^{\mathrm{t}}$", ax=ax1)
sns.histplot(deltaE_plot, bins=120, color="red", stat="density", kde=True, label=r"$\Delta E$", ax=ax1)
ax1.set_xlabel("Energy (Ha)", fontsize=14)
ax1.set_ylabel("Probability Density", fontsize=14)
ax1.tick_params(labelsize=12)
ax1.legend(fontsize=13)
ax1.text(-0.1, 1.05, "(a)", transform=ax1.transAxes, fontsize=14, fontweight="bold")

# (b) Regression
colors = {"ΔE": "red", r"$E^{\mathrm{t}}$": "steelblue"}
for model, group in combined_df.groupby("Model"):
    sns.regplot(
        data=group,
        x="n_atoms",
        y="Target Value",
        scatter_kws={"alpha": 0.4},
        line_kws={"linewidth": 2.5},
        color=colors[model],
        label=model,
        ax=ax2,
        ci=None
    )

ax2.set_xlabel("Number of Atoms", fontsize=14)
ax2.set_ylabel("Target Value", fontsize=14)
ax2.tick_params(labelsize=12)
ax2.legend(fontsize=13, title="Target", title_fontsize=13, loc="upper left", frameon=True)
ax2.text(-0.1, 1.05, "(b)", transform=ax2.transAxes, fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig(save_path, dpi=600)
plt.show()