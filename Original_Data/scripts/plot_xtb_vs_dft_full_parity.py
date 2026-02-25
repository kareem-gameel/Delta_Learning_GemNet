import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score

# High-quality settings for publication
plt.rcParams.update({
    "text.usetex": False,  # Set to True if you want LaTeX rendering (ensure LaTeX is installed)
    "font.family": "serif",
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.figsize": (8, 8),
    "savefig.dpi": 300
})

# File paths
dft_csv = "../ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
xtb_csv = "../ref-corrected_data/tmqm_xtb_ref-corr_neutral.csv"

# Load data
df_dft = pd.read_csv(dft_csv)
df_xtb = pd.read_csv(xtb_csv)

# Ensure matching molecules by mol_id
df_merged = df_dft.merge(df_xtb, on="mol_id", suffixes=("_dft", "_xtb"))

# Extract reference-corrected energies
energy_dft = df_merged["reference_corrected_energy_dft"]
energy_xtb = df_merged["reference_corrected_energy_xtb"]

# Compute RMSE, R², and standard deviation
rmse = np.sqrt(mean_squared_error(energy_dft, energy_xtb))
r2 = r2_score(energy_dft, energy_xtb)
stdev = np.std(energy_dft - energy_xtb)

# Parity Plot
fig, ax = plt.subplots(figsize=(8, 8))
sns.scatterplot(x=energy_dft, y=energy_xtb, alpha=0.5, edgecolor=None)

# Identity line
min_val = min(energy_dft.min(), energy_xtb.min())
max_val = max(energy_dft.max(), energy_xtb.max())
ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

# Annotate metrics in a single box
metrics_text = f"RMSE: {rmse:.3f} Ha\nR²: {r2:.3f}\nStdev: {stdev:.3f} Ha"
ax.text(
    0.05, 0.85, metrics_text,
    transform=ax.transAxes, fontsize=14,
    bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.5", alpha=0.7)
)

# Labels and title
ax.set_xlabel("DFT Reference-Corrected Energy (Ha)")
ax.set_ylabel("xTB Reference-Corrected Energy (Ha)")
ax.set_title("Parity Plot: xTB vs DFT Reference-Corrected Energy")

# Save and Show
plt.savefig("parity_xtb_vs_dft.png", dpi=300, bbox_inches="tight")
plt.show()