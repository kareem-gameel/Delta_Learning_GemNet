import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import linregress

# Ensure output directory exists
os.makedirs("parities/learning_curves", exist_ok=True)

# Load data
delta_df = pd.read_csv("parities/deltaE_metrics.csv")
tot_df = pd.read_csv("parities/totE_metrics.csv")

# Sort and convert subset to numeric
delta_df['subset'] = delta_df['subset'].astype(int)
tot_df['subset'] = tot_df['subset'].astype(int)
delta_df = delta_df.sort_values("subset")
tot_df = tot_df.sort_values("subset")

# Extract x (training %) and y (nMAE)
x_delta = delta_df['subset'].values
y_delta = delta_df['nMAE'].values
x_tot = tot_df['subset'].values
y_tot = tot_df['nMAE'].values

# Perform linear regression in log-log space
slope_delta, intercept_delta, *_ = linregress(np.log10(x_delta), np.log10(y_delta))
slope_tot, intercept_tot, *_ = linregress(np.log10(x_tot), np.log10(y_tot))

# Generate fitted lines
x_fit = np.linspace(min(x_delta), max(x_delta), 100)
y_fit_delta = 10 ** (intercept_delta + slope_delta * np.log10(x_fit))
y_fit_tot = 10 ** (intercept_tot + slope_tot * np.log10(x_fit))

# Plot
plt.figure(figsize=(7, 6))
plt.loglog(x_tot, y_tot, 's', label='Direct ML ($E^t$)', color='blue')
plt.loglog(x_fit, y_fit_tot, '-', color='blue', alpha=0.6,
           label=f'Direct ML fit: slope = {slope_tot:.3f}')
plt.loglog(x_delta, y_delta, 'o', label='ΔML (ΔE)', color='red')
plt.loglog(x_fit, y_fit_delta, '-', color='red', alpha=0.6,
           label=f'ΔML fit: slope = {slope_delta:.3f}')

plt.xlabel("Training Set Size (%)")
plt.ylabel("Normalized MAE (n-MAE)")
plt.title("Learning Efficiency (n-MAE, log-log)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("parities/learning_curves/nMAE_learning_eff_loglog.png", dpi=300)
plt.close()