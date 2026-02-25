import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import linregress

# Load and prepare data
tot_df = pd.read_csv("parities/totE_metrics.csv")
tot_df['subset'] = tot_df['subset'].astype(int)
tot_df = tot_df.sort_values("subset").reset_index(drop=True)

# Full data
x_all = tot_df['subset'].values
y_all = tot_df['nMAE'].values

# Variations
variations = {
    "A) Full fit": (x_all, y_all, 'black'),
    "B) Excl. 5%": (x_all[1:], y_all[1:], 'blue'),
    "C) Excl. 10%": (np.delete(x_all, 1), np.delete(y_all, 1), 'green'),
    "D) Excl. 5% & 10%": (x_all[2:], y_all[2:], 'red')
}

# Plotting
plt.figure(figsize=(8, 6))
x_fit = np.linspace(min(x_all), max(x_all), 100)

for label, (x, y, color) in variations.items():
    slope, intercept, *_ = linregress(np.log10(x), np.log10(y))
    y_fit = 10 ** (intercept + slope * np.log10(x_fit))
    plt.loglog(x, y, 's', color=color, label=f"{label}  α = {abs(slope):.3f}", markersize=8)
    plt.loglog(x_fit, y_fit, '-', color=color, linewidth=2)

plt.xlabel("Training Set Size (%)")
plt.ylabel("n-MAE (log scale)")
plt.title("Effect of Early Samples on Scaling Exponent (Direct ML Only)", fontsize=13)
plt.grid(True, which="both", linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()

# Save
os.makedirs("parities/learning_curves", exist_ok=True)
plt.savefig("parities/learning_curves/directML_nMAE_variations.png", dpi=300)
plt.show()