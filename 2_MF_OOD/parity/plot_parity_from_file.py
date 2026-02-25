import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the data
df = pd.read_csv("true_vs_prediction_mixed.csv")


# Function to plot parity plots side by side
def parity_plot_subplot(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    comparisons = [
        ("xtb", "xTB vs DFT", "xTB Energy (Ha)", "parity_xtb_dft.png"),
        ("xtb+deltaE_predicted", "xTB+ΔE vs DFT", "xTB + ΔE Energy (Ha)", "parity_xtb_deltaE_dft.png"),
        ("totE_predicted", "totE_predicted vs DFT", "Total Energy Predicted (Ha)", "parity_totE_predicted_dft.png")
    ]

    for ax, (pred_col, title, ylabel, filename) in zip(axes, comparisons):
        true = df["dft"]
        pred = df[pred_col]

        mae = mean_absolute_error(true, pred)
        rmse = mean_squared_error(true, pred, squared=False)
        r2 = r2_score(true, pred)
        stdev = (true - pred).std()

        sns.scatterplot(x=true, y=pred, alpha=0.6, ax=ax)
        min_val, max_val = min(true.min(), pred.min()), max(true.max(), pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], '--', color='black')

        metrics = f"MAE: {mae:.3f}\nRMSE: {rmse:.3f}\nR²: {r2:.3f}\nStdev: {stdev:.3f}"
        ax.text(0.05, 0.85, metrics, transform=ax.transAxes, fontsize=12,
                bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

        ax.set_xlabel("DFT Energy (Ha)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig("parity_plots_combined.png", dpi=300, bbox_inches='tight')
    plt.show()


# Generate the parity plots in one figure
parity_plot_subplot(df)
