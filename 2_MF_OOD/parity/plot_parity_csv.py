import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load true energies
true_df = pd.read_csv('../test_set/cctba_dimers_true_energies_with_deltaE.csv')

# Load predicted deltaE and total energy CSV files
pred_deltaE_df = pd.read_csv('../predictions/cctba_deltaE_predictions.csv')
pred_totE_df = pd.read_csv('../predictions/cctba_totE_predictions.csv')

# Merge predictions with true values based on mol_id
merged_deltaE = pd.merge(true_df, pred_deltaE_df, on='mol_id')
merged_totE = pd.merge(true_df, pred_totE_df, on='mol_id')

# Function to plot parity plot
def parity_plot(true, pred, title, xlabel, ylabel, filename):
    mae = mean_absolute_error(true, pred)
    rmse = mean_squared_error(true, pred, squared=False)
    r2 = r2_score(true, pred)
    stdev = (true - pred).std()

    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=true, y=pred, alpha=0.6)

    min_val, max_val = min(true.min(), pred.min()), max(true.max(), pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], '--', color='black')

    metrics = f"MAE: {mae:.3f}\nRMSE: {rmse:.3f}\nR²: {r2:.3f}\nStdev: {stdev:.3f}"
    plt.text(0.05, 0.85, metrics, transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

# Plot parity for deltaE
parity_plot(
    merged_deltaE['deltaE'], merged_deltaE['predicted_deltaE'],
    'DeltaE Parity Plot', 'True deltaE (Ha)', 'Predicted deltaE (Ha)',
    'parity_deltaE_cctba.png'
)

# Plot parity for total energy
parity_plot(
    merged_totE['reference_corrected_energy_dft'], merged_totE['predicted_deltaE'],
    'Total Energy Parity Plot', 'True Total Energy (Ha)', 'Predicted Total Energy (Ha)',
    'parity_totE_cctba.png'
)
