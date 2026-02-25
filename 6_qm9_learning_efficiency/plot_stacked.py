import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import linregress

# Load and prepare data
delta_df = pd.read_csv("parities/deltaE_metrics.csv")
tot_df = pd.read_csv("parities/totE_metrics.csv")

delta_df['subset'] = delta_df['subset'].astype(int)
tot_df['subset'] = tot_df['subset'].astype(int)
delta_df = delta_df.sort_values("subset").reset_index(drop=True)
tot_df = tot_df.sort_values("subset").reset_index(drop=True)

# Values
x_delta = delta_df['subset'].values
y_delta = delta_df['nMAE'].values
x_tot = tot_df['subset'].values
y_tot = tot_df['nMAE'].values

# Log-log fit
slope_delta, intercept_delta, *_ = linregress(np.log10(x_delta), np.log10(y_delta))
slope_tot, intercept_tot, *_ = linregress(np.log10(x_tot), np.log10(y_tot))
x_fit = np.linspace(min(x_delta), max(x_delta), 100)
y_fit_delta = 10 ** (intercept_delta + slope_delta * np.log10(x_fit))
y_fit_tot = 10 ** (intercept_tot + slope_tot * np.log10(x_fit))

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw={'hspace': 0.25})

# Top: Absolute (linear)
ax1.plot(x_tot, y_tot, 's-', color='blue', label='Direct ML ($E^t$)', linewidth=2, markersize=8)
ax1.plot(x_delta, y_delta, 'o-', color='red', label='ΔML (ΔE)', linewidth=2, markersize=8)
ax1.set_ylabel("Normalized MAE (n-MAE)")
ax1.set_title("(a) Absolute Performance", loc='left', fontsize=13)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend()

# Bottom: Log-log (scaling behavior)
ax2.loglog(x_tot, y_tot, 's', color='blue', label='Direct ML ($E^t$)', markersize=8)
ax2.loglog(x_fit, y_fit_tot, '-', color='blue', alpha=0.7, linewidth=2)
ax2.loglog(x_delta, y_delta, 'o', color='red', label='ΔML (ΔE)', markersize=8)
ax2.loglog(x_fit, y_fit_delta, '-', color='red', alpha=0.7, linewidth=2)
ax2.set_xlabel("Training Set Size (%)")
ax2.set_ylabel("n-MAE (log scale)")
ax2.set_title("(b) Scaling Behavior (log-log)", loc='left', fontsize=13)
ax2.grid(True, which="both", linestyle=':', alpha=0.6)
ax2.legend()

# Annotate α values directly on the curves
ax2.text(15, y_fit_tot[10]*1.0, f"$\\alpha$ = {abs(slope_tot):.3f}", color='blue', fontsize=12)
ax2.text(20, y_fit_delta[20]*1.1, f"$\\alpha$ = {abs(slope_delta):.3f}", color='red', fontsize=12)

# Save and show
os.makedirs("parities/learning_curves", exist_ok=True)
plt.tight_layout()
plt.savefig("parities/learning_curves/nMAE_learning_eff_stacked_labeled.png", dpi=300)
plt.show()