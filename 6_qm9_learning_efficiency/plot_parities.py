import os
import numpy as np
import lmdb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# High-quality plotting settings
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 11,
    "figure.figsize": (8, 6),
    "savefig.dpi": 300
})


# Function to load true values from LMDB
def load_true_values(lmdb_path):
    true_values = {}
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key != b'length':
                data = pickle.loads(value)
                true_values[data.sid] = data.y_relaxed
    return true_values


# Settings
modes = ['deltaE', 'totE']
subsets = ['5', '10', '25', '50','75','100']
parity_dir = 'parities'
os.makedirs(parity_dir, exist_ok=True)

# Master CSV storage
all_metrics = {
    'deltaE': [],
    'totE': []
}

for mode in modes:
    # Directory structure
    mode_parity_dir = os.path.join(parity_dir, mode, 'png_files')
    os.makedirs(mode_parity_dir, exist_ok=True)

    for subset in subsets:
        # Load prediction npz
        if mode == 'deltaE':
            pred_path = f'predictions/deltaE/predictions_learning_eff_qm9OOD_deltaE_{subset}.npz'
            lmdb_path = f'lmdb_files/deltaE/qm9_deltaE_test.lmdb'
        else:
            pred_path = f'predictions/totE/predictions_learning_eff_qm9OOD_ref-corrE_{subset}.npz'
            lmdb_path = f'lmdb_files/totE/qm9_dft_ref-corr_test.lmdb'

        data = np.load(pred_path)
        preds = data['energy'].flatten()
        ids = data['ids']

        # Load true values
        true_dict = load_true_values(lmdb_path)
        trues = np.array([true_dict[int(i)] for i in ids])
        residuals = trues - preds

        # Raw metrics
        mae = mean_absolute_error(trues, preds)
        rmse = np.sqrt(mean_squared_error(trues, preds))
        r2 = r2_score(trues, preds)
        std_resid = np.std(residuals)

        # Normalized metrics
        q1 = np.percentile(trues, 25)
        q3 = np.percentile(trues, 75)
        iqr = q3 - q1
        nmae = mae / iqr
        nrmse = rmse / iqr
        nstd_resid = std_resid / iqr

        # Save metrics to master table
        all_metrics[mode].append({
            'subset': subset,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'Residual_Stdev': std_resid,
            'Target_IQR': iqr,
            'nMAE': nmae,
            'nRMSE': nrmse,
            'nResidual_Stdev': nstd_resid
        })

        # Plot
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.scatterplot(x=trues, y=preds, alpha=0.5, edgecolor=None)
        min_val = min(trues.min(), preds.min())
        max_val = max(trues.max(), preds.max())
        ax.plot([min_val, max_val], [min_val, max_val], "--", color="black", lw=2)

        ax.text(0.05, 0.85,
                f"R²: {r2:.3f}\nMAE: {mae:.3f} Ha\nRMSE: {rmse:.3f} Ha\nResiduals Stdev: {std_resid:.3f} Ha",
                transform=ax.transAxes, fontsize=13,
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.8))

        ax.text(0.60, 0.05,
                f"Target IQR: {iqr:.3f} Ha\nn-MAE: {nmae:.3f}\nn-RMSE: {nrmse:.3f}\nn-Residuals Stdev: {nstd_resid:.3f}",
                transform=ax.transAxes, fontsize=12,
                bbox=dict(facecolor="#f0f0f0", edgecolor="black", boxstyle="round,pad=0.4", alpha=0.9),
                color="red")

        ax.set_xlabel("True Energy (Ha)")
        ax.set_ylabel("Predicted Energy (Ha)")
        ax.set_title(f"{mode} Parity Plot - Train {subset}%")

        # Save plot
        fig.savefig(os.path.join(mode_parity_dir, f"{mode}_parity_{subset}.png"), bbox_inches='tight')
        plt.close()

# Save metrics to CSV
for mode in modes:
    df = pd.DataFrame(all_metrics[mode])
    df.to_csv(os.path.join(parity_dir, f"{mode}_metrics.csv"), index=False)