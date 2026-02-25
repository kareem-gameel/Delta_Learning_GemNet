import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# High-quality settings for publication
plt.rcParams.update({
    "text.usetex": False,  # Set to True if you want LaTeX rendering (ensure LaTeX is installed)
    "font.family": "serif",
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.figsize": (12, 6),
    "savefig.dpi": 300
})

# File paths
dft_csv = "../ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
xtb_csv = "../ref-corrected_data/tmqm_xtb_ref-corr_neutral.csv"

# Load data
df_dft = pd.read_csv(dft_csv)
df_xtb = pd.read_csv(xtb_csv)

# Extract reference-corrected energies
energy_dft = df_dft["reference_corrected_energy"]
energy_xtb = df_xtb["reference_corrected_energy"]

# Create histogram plot
fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

# DFT Histogram
sns.histplot(energy_dft, bins=100, kde=True, color="blue", alpha=0.7, ax=ax[0])
ax[0].set_title("DFT Reference-Corrected Energy Distribution")
ax[0].set_xlabel("Energy (Ha)")
ax[0].set_ylabel("Frequency")

# xTB Histogram
sns.histplot(energy_xtb, bins=100, kde=True, color="red", alpha=0.7, ax=ax[1])
ax[1].set_title("xTB Reference-Corrected Energy Distribution")
ax[1].set_xlabel("Energy (Ha)")

# Adjust layout and save
plt.tight_layout()
plt.savefig("energy_histograms.png", dpi=300, bbox_inches="tight")
plt.show()