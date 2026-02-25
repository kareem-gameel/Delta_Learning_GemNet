import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# === Paths to CSV files ===
totE_csv = "../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
deltaE_csv = "../../Original_Data/csv_files/tmqm_deltaE_qchem.csv"

# === Load data ===
df_totE = pd.read_csv(totE_csv)
df_deltaE = pd.read_csv(deltaE_csv)

# === Extract relevant columns ===
totE_values = df_totE["reference_corrected_energy"].values
deltaE_values = df_deltaE["deltaE"].values

# === Compute 10% cutoffs ===
def get_cutoffs(arr):
    lower = np.percentile(arr, 10)
    upper = np.percentile(arr, 90)
    return lower, upper

totE_lower, totE_upper = get_cutoffs(totE_values)
deltaE_lower, deltaE_upper = get_cutoffs(deltaE_values)

# === Plotting ===
plt.figure(figsize=(14, 6))

# Total Energy plot
plt.subplot(1, 2, 1)
plt.hist(totE_values, bins=100, color="skyblue", edgecolor="black")
plt.axvline(totE_lower, color='red', linestyle='--', label='10th percentile')
plt.axvline(totE_upper, color='red', linestyle='--', label='90th percentile')
plt.title("tmQM Total Energy Distribution (Ref-Corrected)")
plt.xlabel("Total Energy (Ha)")
plt.ylabel("Count")
plt.legend()

# DeltaE plot
plt.subplot(1, 2, 2)
plt.hist(deltaE_values, bins=100, color="lightgreen", edgecolor="black")
plt.axvline(deltaE_lower, color='red', linestyle='--', label='10th percentile')
plt.axvline(deltaE_upper, color='red', linestyle='--', label='90th percentile')
plt.title("tmQM ΔE Distribution (DFT - xTB)")
plt.xlabel("ΔE (Ha)")
plt.ylabel("Count")
plt.legend()

plt.tight_layout()
plt.savefig("tmqm_totE_deltaE_distributions.png", dpi=300)
plt.show()
