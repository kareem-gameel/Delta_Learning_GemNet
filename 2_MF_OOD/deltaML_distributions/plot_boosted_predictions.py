import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import numpy as np

# Paths to CSVs
datasets = {
    "Continent Train": "deltaML_data/combined_train_predictions.csv",
    "Continent Val": "deltaML_data/combined_val_predictions.csv",
    "Island Test": "deltaML_data/combined_test_predictions.csv"
}

# Plotting function
def plot_parity(ax, y_true, y_pred, title):
    residuals = y_true - y_pred
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    rsq = pearsonr(y_true, y_pred)[0] ** 2
    resid_std = np.std(residuals)

    ax.scatter(y_true, y_pred, alpha=0.5, edgecolor='k', s=20)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    ax.set_title(title)
    ax.set_xlabel("DFT Energy (Ha)")
    ax.set_ylabel("Predicted Energy (Ha)")

    text = f"MAE = {mae:.4f}\nRMSE = {rmse:.4f}\nR² = {r2:.4f}\nRSQ = {rsq:.4f}\nSTD(Δ) = {resid_std:.4f}"
    ax.text(0.05, 0.95, text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

# Create grid plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

for idx, (label, csv_path) in enumerate(datasets.items()):
    df = pd.read_csv(csv_path)
    y_true = df["DFT"].values
    y_pred = df["totE_plus_deltaML"].values
    plot_parity(axes[idx], y_true, y_pred, label)

plt.tight_layout()
plt.savefig("parity_totE_plus_deltaML.png", dpi=300, bbox_inches='tight')
plt.show()