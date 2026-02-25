import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import skew

# === Paths to CSV files ===
totE_csv = "../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
deltaE_csv = "../Original_Data/csv_files/tmqm_deltaE_qchem.csv"

# === Load data ===
df_totE = pd.read_csv(totE_csv)
df_deltaE = pd.read_csv(deltaE_csv)

# === Extract values ===
totE = df_totE["reference_corrected_energy"].values
deltaE = df_deltaE["deltaE"].values

# === Trim extremes for plotting (2.5–97.5 percentile) ===
totE_pmin, totE_pmax = np.percentile(totE, [1, 99])
deltaE_pmin, deltaE_pmax = np.percentile(deltaE, [1, 99])

totE_plot = totE[(totE >= totE_pmin) & (totE <= totE_pmax)]
deltaE_plot = deltaE[(deltaE >= deltaE_pmin) & (deltaE <= deltaE_pmax)]

# === Stats ===
def describe(arr):
    return {
        "μ": np.mean(arr),
        "σ": np.std(arr),
        "IQR": np.percentile(arr, 75) - np.percentile(arr, 25),
        "Skew": skew(arr)
    }

stats_totE = describe(totE)
stats_deltaE = describe(deltaE)

# === Plot ===
plt.figure(figsize=(10, 6))
plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

sns.histplot(totE_plot, bins=120, color="steelblue", stat="density", kde=True, label="Eₜₒₜ")
sns.histplot(deltaE_plot, bins=120, color="red", stat="density", kde=True, label="ΔE")

# Labels and legend with larger fonts
#plt.title("Distribution of Learning Targets (tmQM)", fontsize=16)
plt.xlabel("Energy (Ha)", fontsize=14)
plt.ylabel("Probability Density", fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=13)

plt.tight_layout()
plt.savefig("tmqm_totE_deltaE_distributions_final.png", dpi=300)
plt.show()

