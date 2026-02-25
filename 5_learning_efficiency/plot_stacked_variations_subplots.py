import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import linregress

# Load and sort
tot_df = pd.read_csv("parities/totE_metrics.csv")
tot_df['subset'] = tot_df['subset'].astype(int)
tot_df = tot_df.sort_values("subset").reset_index(drop=True)

# Extract full data
x_all = tot_df['subset'].values
y_all = tot_df['nMAE'].values

# Define variations
variations = {
    "A) Full Fit": (x_all, y_all),
    "B) Excl. 5%": (x_all[1:], y_all[1:]),
    "C) Excl. 10%": (np.delete(x_all, 1), np.delete(y_all, 1)),
    "D) Excl. 5% & 10%": (x_all[2:], y_all[2:])
}

# Setup plots
fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
axs = axs.flatten()
x_fit = np.linspace(min(x_all), max(x_all), 100)

# Loop through each subplot
for ax, (title, (x, y)) in zip(axs, variations.items()):
    slope, intercept, *_ = linregress(np.log10(x), np.log10(y))
    y_fit = 10 ** (intercept + slope * np.log10(x_fit))

    ax.loglog(x, y, 's', color='blue', markersize=8, label='Data')
    ax.loglog(x_fit, y_fit, '-', color='black', linewidth=2, label='Fit')
    ax.set_title(title, loc='left', fontsize=12)
    ax.text(0.05, 0.05, f"$\\alpha$ = {abs(slope):.3f}",
            transform=ax.transAxes, fontsize=12, color='darkred')
    ax.grid(True, which="both", linestyle=':', alpha=0.6)

# Shared labels
fig.text(0.5, 0.04, "Training Set Size (%)", ha='center', fontsize=12)
fig.text(0.04, 0.5, "n-MAE (log scale)", va='center', rotation='vertical', fontsize=12)

plt.tight_layout(rect=[0.05, 0.05, 1, 1])
os.makedirs("parities/learning_curves", exist_ok=True)
plt.savefig("parities/learning_curves/directML_nMAE_variation_grid.png", dpi=300)
plt.show()