import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

# === Load data ===
df = pd.read_csv("test_all_features.csv")

# === Drop non-numeric columns ===
features_df = df.drop(columns=["mol_id"])

# === Initialize summary ===
summary = []

# === Analyze each feature ===
for col in features_df.columns:
    data = features_df[col].values
    sk = skew(data)
    kurt = kurtosis(data)
    needs_log = (sk > 1) and (kurt > 3)
    summary.append((col, sk, kurt, needs_log))

    # Plot histogram
    plt.figure()
    plt.hist(data, bins=50)
    plt.title(f"{col} — Skew: {sk:.2f}, Kurtosis: {kurt:.2f}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"hist_{col}.png")
    plt.close()

# === Print summary ===
print(f"{'Feature':30s} {'Skew':>10s} {'Kurtosis':>10s} {'Recommend Log':>15s}")
for col, sk, kurt, flag in summary:
    print(f"{col:30s} {sk:10.3f} {kurt:10.3f} {str(flag):>15s}")
