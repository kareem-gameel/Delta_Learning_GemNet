import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

# --- Load predictions ---
pred_df = pd.read_csv("../4_Cross_Domain/predictions/qm9_tmqm-BoE_residuals_prediced_by_tmqm-trained_GNN_low_deg.csv")
pred_df = pred_df[['mol_id', 'predicted_residual']]

# --- Load ground truths ---
coeff_df = pd.read_csv("qm9_totE_coefficients_residuals.csv")      # BoE-only residuals
reg_df   = pd.read_csv("qm9_totE_regression_residuals.csv")        # Regression residuals

# --- Align by mol_id ---
merged_coeff = pred_df.merge(coeff_df, on="mol_id", how="inner")
merged_reg   = pred_df.merge(reg_df, on="mol_id", how="inner")

print(f"Aligned {len(merged_coeff)} with coefficients residuals")
print(f"Aligned {len(merged_reg)} with regression residuals")

# --- Helper: compute metrics ---
def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    pearson_r, _ = pearsonr(y_true, y_pred)
    return mae, rmse, r2, pearson_r**2, np.std(y_true - y_pred)

# --- Parity plot function ---
def parity_plot(ax, y_true, y_pred, title):
    mae, rmse, r2, pearson_r2, resid_std = compute_metrics(y_true, y_pred)
    ax.scatter(y_true, y_pred, s=10, alpha=0.5, edgecolors="none")
    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    ax.set_xlabel("True Residual (Ha)")
    ax.set_ylabel("Predicted Residual (Ha)")
    ax.set_title(title)
    textstr = (
        f"R²: {r2:.3f}\n"
        f"Pearson r²: {pearson_r2:.3f}\n"
        f"MAE: {mae:.3f} Ha\n"
        f"RMSE: {rmse:.3f} Ha\n"
        f"Std: {resid_std:.3f} Ha"
    )
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.5))

# --- Plot side by side ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

parity_plot(
    axes[0],
    merged_coeff["coefficients_residual_no_intercept"].to_numpy(),
    merged_coeff["predicted_residual"].to_numpy(),
    "QM9: Predicted vs Coefficients Residuals (no intercept)"
)

parity_plot(
    axes[1],
    merged_reg["regression_residual"].to_numpy(),
    merged_reg["predicted_residual"].to_numpy(),
    "QM9: Predicted vs Regression Residuals (with intercept)"
)

plt.tight_layout()
plt.show()