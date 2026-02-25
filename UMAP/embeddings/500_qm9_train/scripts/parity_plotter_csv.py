import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Set working directory and paths
base_dir = os.path.dirname(os.path.dirname(__file__))  # One level up from parity/
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
output_path = os.path.join(base_dir, "png_files", "parity_plot_tmqm.png")

# Load data
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)

# Merge on mol_id
df_merged = pd.merge(df_true, df_pred, on="mol_id")

# Calculate metrics
y_true = df_merged["deltaE"]
y_pred = df_merged["predicted_deltaE"]

mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred, squared=False)
r2 = r2_score(y_true, y_pred)

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_true, y_pred, alpha=0.7, s=20, edgecolors='k')

# y = x reference line
min_val = min(y_true.min(), y_pred.min())
max_val = max(y_true.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], '--', color='gray', linewidth=1)

plt.xlabel("True ΔE")
plt.ylabel("Predicted ΔE")
plt.title("Parity Plot: 500 tmQM Predictions vs True ΔE")

# Add metrics as text
plt.text(0.05, 0.95, f"MAE = {mae:.3f} Ha\nRMSE = {rmse:.3f} Ha\nR² = {r2:.3f}",
         transform=plt.gca().transAxes,
         verticalalignment='top',
         bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.4'))

plt.grid(True)
plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ Parity plot saved to: {output_path}")