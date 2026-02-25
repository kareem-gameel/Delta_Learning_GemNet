import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Load data
delta_df = pd.read_csv("parities/deltaE_metrics.csv")
tot_df = pd.read_csv("parities/totE_metrics.csv")

# Clean and sort
delta_df['subset'] = delta_df['subset'].astype(int)
tot_df['subset'] = tot_df['subset'].astype(int)
delta_df = delta_df.sort_values("subset")
tot_df = tot_df.sort_values("subset")

# Extract values
x_delta = delta_df['subset'].values
y_delta = delta_df['nMAE'].values
x_tot = tot_df['subset'].values
y_tot = tot_df['nMAE'].values

# Plot
plt.figure(figsize=(8, 6))
plt.loglog(x_tot, y_tot, 's-', color='blue', label='Direct ML ($E^t$)', linewidth=2, markersize=8)
plt.loglog(x_delta, y_delta, 'o-', color='red', label='ΔML (ΔE)', linewidth=2, markersize=8)

# Set x and y ticks manually to only show desired values
x_ticks = [5, 10, 25, 50, 100]
y_ticks = [0.01, 0.02, 0.05, 0.1, 0.2]

plt.xticks(x_ticks, [str(t) for t in x_ticks])
plt.yticks(y_ticks, [f"{t:.2f}" for t in y_ticks])

# Set limits to cut out noisy extra space
plt.xlim(5, 100)
plt.ylim(0.01, 0.2)

plt.grid(True, which="both", ls=":", color='gray', alpha=0.7)
plt.xlabel("Training Set Size (%) — log scale", fontsize=13)
plt.ylabel("Normalized MAE (n-MAE) — log scale", fontsize=13)
plt.title("Learning Efficiency (n-MAE) — Log-Log Scale", fontsize=14)
plt.legend()
plt.tight_layout()

os.makedirs("parities/learning_curves", exist_ok=True)
plt.savefig("parities/learning_curves/nMAE_loglog_readable_FIXED.png", dpi=300)
plt.show()