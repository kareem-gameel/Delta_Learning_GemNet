import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load CSVs
qm9_dft = pd.read_csv("qm9_dft_ref-corr_gaussian.csv").set_index("mol_id")
qm9_xtb = pd.read_csv("qm9_xtb_ref-corr.csv").set_index("mol_id")
tmqm_dft = pd.read_csv("tmqm_dft_ref-corr_neutral.csv").set_index("mol_id")
tmqm_xtb = pd.read_csv("tmqm_xtb_ref-corr_neutral.csv").set_index("mol_id")

def plot_parity(dft_df, xtb_df, dataset_name, filename):
    # Align by mol_id
    common_ids = dft_df.index.intersection(xtb_df.index)
    dft_vals = dft_df.loc[common_ids].iloc[:, -1].values  # last column
    xtb_vals = xtb_df.loc[common_ids].iloc[:, -1].values  # last column

    # Metrics
    mae = mean_absolute_error(dft_vals, xtb_vals)
    rmse = np.sqrt(mean_squared_error(dft_vals, xtb_vals))
    r2 = r2_score(dft_vals, xtb_vals)
    residuals = dft_vals - xtb_vals
    resid_stdev = np.std(residuals)
    q1, q3 = np.percentile(dft_vals, [25, 75])
    iqr = q3 - q1
    nmae = mae / iqr
    nrmse = rmse / iqr
    nresid_stdev = resid_stdev / iqr

    # Plot
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=dft_vals, y=xtb_vals, alpha=0.5, edgecolor=None)
    minval = min(dft_vals.min(), xtb_vals.min())
    maxval = max(dft_vals.max(), xtb_vals.max())
    plt.plot([minval, maxval], [minval, maxval], "--", color="black", lw=2)

    # Metric boxes
    plt.text(0.05, 0.85,
             f"R²: {r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nStdev: {resid_stdev:.3f} Ha",
             transform=plt.gca().transAxes,
             fontsize=13, bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))

    plt.text(0.60, 0.05,
             f"IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Stdev: {nresid_stdev:.3f}",
             transform=plt.gca().transAxes,
             fontsize=12, color="red",
             bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9))

    plt.xlabel("DFT Reference-Corrected Energy (Ha)")
    plt.ylabel("xTB Reference-Corrected Energy (Ha)")
    plt.title(f"{dataset_name}: xTB vs DFT")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# Run for both datasets
plot_parity(qm9_dft, qm9_xtb, "QM9", "qm9_xtb_vs_dft_gaussian.png")
plot_parity(tmqm_dft, tmqm_xtb, "tmQM", "tmqm_xtb_vs_dft.png")