import pandas as pd
import matplotlib.pyplot as plt
import os

# Create output directory
os.makedirs("parities/learning_curves", exist_ok=True)

# Load the metric CSV files
delta_df = pd.read_csv("parities/deltaE_metrics.csv")
tot_df = pd.read_csv("parities/totE_metrics.csv")

# Ensure subset is numeric and sort
delta_df['subset'] = delta_df['subset'].astype(int)
tot_df['subset'] = tot_df['subset'].astype(int)
delta_df = delta_df.sort_values("subset")
tot_df = tot_df.sort_values("subset")

# Plot R² comparison vs. training size
plt.figure(figsize=(7, 6))

# Direct ML (E^t) — BLUE
plt.plot(
    tot_df['subset'], tot_df['R2'],
    marker='s', label='Direct ML ($E^t$)',
    linewidth=2, color='blue'
)

# ΔML (ΔE) — RED
plt.plot(
    delta_df['subset'], delta_df['R2'],
    marker='o', label='ΔML (ΔE)',
    linewidth=2, color='red'
)

plt.xlabel("Training Set Size (%)")
plt.ylabel("$R^2$ Score")
plt.title("Learning Efficiency Comparison ($R^2$)")
plt.ylim(0.95, 1.001)  # Adjust as needed
plt.legend()
plt.grid(True)
plt.savefig("parities/learning_curves/r2_learning_eff_comparison.png", dpi=300, bbox_inches="tight")
plt.close()
