import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis

# === Paths to CSV files ===
totE_csv = "../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
deltaE_csv = "../Original_Data/csv_files/tmqm_deltaE_qchem.csv"

# === Load data ===
df_totE = pd.read_csv(totE_csv)
df_deltaE = pd.read_csv(deltaE_csv)

# === Extract values ===
totE = df_totE["reference_corrected_energy"].values
deltaE = df_deltaE["deltaE"].values

# === Define metrics ===
def compute_stats(arr):
    return {
        "Mean": np.mean(arr),
        "Standard Deviation": np.std(arr),
        "Interquartile Range (IQR)": np.percentile(arr, 75) - np.percentile(arr, 25),
        "Skewness": skew(arr),
        "Kurtosis": kurtosis(arr),
        "Minimum": np.min(arr),
        "Maximum": np.max(arr),
        "10th Percentile": np.percentile(arr, 10),
        "90th Percentile": np.percentile(arr, 90),
        "Range": np.max(arr) - np.min(arr),
    }

# === Compute metrics ===
stats_totE = compute_stats(totE)
stats_deltaE = compute_stats(deltaE)

# === Save to text file ===
with open("tmqm_target_distribution_stats.txt", "w") as f:
    f.write("Distribution Statistics for tmQM Targets\n")
    f.write("=======================================\n\n")

    f.write("E_tot (atom-reference-corrected):\n")
    for k, v in stats_totE.items():
        f.write(f"  {k}: {v:.6f}\n")

    f.write("\nΔE (DFT - xTB):\n")
    for k, v in stats_deltaE.items():
        f.write(f"  {k}: {v:.6f}\n")