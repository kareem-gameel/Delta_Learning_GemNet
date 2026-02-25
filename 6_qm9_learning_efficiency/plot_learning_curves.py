import pandas as pd
import matplotlib.pyplot as plt
import os

# Create output directory
os.makedirs("parities/learning_curves", exist_ok=True)

# Load the metric CSV files
delta_df = pd.read_csv("parities/deltaE_metrics.csv")
tot_df = pd.read_csv("parities/totE_metrics.csv")

# Ensure subset is treated as numeric for proper sorting
delta_df['subset'] = delta_df['subset'].astype(int)
tot_df['subset'] = tot_df['subset'].astype(int)

# Sort by subset size
delta_df = delta_df.sort_values("subset")
tot_df = tot_df.sort_values("subset")

# Plot raw MAE for deltaE
plt.figure(figsize=(6, 5))
plt.plot(delta_df['subset'], delta_df['MAE'], marker='o', label='ΔML (deltaE)')
plt.xlabel("Training Set Size (%)")
plt.ylabel("MAE (Ha)")
plt.title("Learning Efficiency: ΔML (deltaE)")
plt.grid(True)
plt.savefig("parities/learning_curves/deltaE_learning_eff_mae.png", dpi=300, bbox_inches="tight")
plt.close()

# Plot raw MAE for totE
plt.figure(figsize=(6, 5))
plt.plot(tot_df['subset'], tot_df['MAE'], marker='o', label='Direct ML (totE)', color='orange')
plt.xlabel("Training Set Size (%)")
plt.ylabel("MAE (Ha)")
plt.title("Learning Efficiency: Direct ML (totE)")
plt.grid(True)
plt.savefig("parities/learning_curves/totE_learning_eff_mae.png", dpi=300, bbox_inches="tight")
plt.close()

# Plot normalized MAE comparison with new styling and label order
plt.figure(figsize=(7, 6))

# Direct ML (E^t) — BLUE — first in legend
plt.plot(
    tot_df['subset'], tot_df['nMAE'],
    marker='s', label='Direct ML ($E^t$)',
    linewidth=2, color='blue'
)

# ΔML (ΔE) — RED — second in legend
plt.plot(
    delta_df['subset'], delta_df['nMAE'],
    marker='o', label='ΔML (ΔE)',
    linewidth=2, color='red'
)

plt.xlabel("Training Set Size (%)")
plt.ylabel("Normalized MAE (n-MAE)")
plt.title("Learning Efficiency Comparison (n-MAE)")
plt.legend()
plt.grid(True)
plt.savefig("parities/learning_curves/nMAE_learning_eff_comparison.png", dpi=300, bbox_inches="tight")
plt.close()