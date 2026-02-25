import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load true energies
true_df = pd.read_csv('../test_set/cctba_dimers_true_energies_with_deltaE.csv')

# Load predicted deltaE and total energy CSV files
pred_deltaE_df = pd.read_csv('../predictions/cctba_deltaE_predictions.csv')
pred_totE_df = pd.read_csv('../predictions/cctba_totE_predictions.csv')

# Merge predictions with true values based on mol_id
merged_deltaE = pd.merge(true_df, pred_deltaE_df, on='mol_id')
merged_totE = pd.merge(true_df, pred_totE_df, on='mol_id')

# Compute bias (mean error) for both models
bias_deltaE = (merged_deltaE['predicted_deltaE'] - merged_deltaE['deltaE']).mean()
bias_totE = (merged_totE['predicted_deltaE'] - merged_totE['reference_corrected_energy_dft']).mean()

# Apply bias correction
merged_deltaE['corrected_predicted_deltaE'] = merged_deltaE['predicted_deltaE'] - bias_deltaE
merged_totE['corrected_predicted_totE'] = merged_totE['predicted_deltaE'] - bias_totE

# Function to plot parity plots
def parity_plot(true, pred, corrected_pred, title, xlabel, ylabel, filename):
    # Compute metrics before correction
    mae_before = mean_absolute_error(true, pred)
    rmse_before = mean_squared_error(true, pred, squared=False)
    stdev_before = np.std(true - pred)
    r2_before = r2_score(true, pred)

    # Compute metrics after correction
    mae_after = mean_absolute_error(true, corrected_pred)
    rmse_after = mean_squared_error(true, corrected_pred, squared=False)
    stdev_after = np.std(true - corrected_pred)
    r2_after = r2_score(true, corrected_pred)

    plt.figure(figsize=(12, 6))

    # Original predictions plot
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=true, y=pred, alpha=0.6)
    min_val, max_val = min(true.min(), pred.min()), max(true.max(), pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], '--', color='black')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f'{title} (Before Correction)')
    metrics_before = (
        f"MAE: {mae_before:.3f} Ha\n"
        f"RMSE: {rmse_before:.3f} Ha\n"
        f"R²: {r2_before:.3f}\n"
        f"Stdev: {stdev_before:.3f} Ha"
    )
    plt.text(0.05, 0.85, metrics_before, transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    # Corrected predictions plot
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=true, y=corrected_pred, alpha=0.6)
    min_val, max_val = min(true.min(), corrected_pred.min()), max(true.max(), corrected_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], '--', color='black')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f'{title} (After Bias Correction)')
    metrics_after = (
        f"MAE: {mae_after:.3f} Ha\n"
        f"RMSE: {rmse_after:.3f} Ha\n"
        f"R²: {r2_after:.3f}\n"
        f"Stdev: {stdev_after:.3f} Ha"
    )
    plt.text(0.05, 0.85, metrics_after, transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

# Plot parity for deltaE (before and after correction)
parity_plot(
    merged_deltaE['deltaE'], merged_deltaE['predicted_deltaE'], merged_deltaE['corrected_predicted_deltaE'],
    'DeltaE Parity Plot', 'True deltaE (Ha)', 'Predicted deltaE (Ha)',
    'parity_deltaE_cctba_corrected.png'
)

# Plot parity for total energy (before and after correction)
parity_plot(
    merged_totE['reference_corrected_energy_dft'], merged_totE['predicted_deltaE'], merged_totE['corrected_predicted_totE'],
    'Total Energy Parity Plot', 'True Total Energy (Ha)', 'Predicted Total Energy (Ha)',
    'parity_totE_cctba_corrected.png'
)
