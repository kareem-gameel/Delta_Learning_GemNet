import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
kde_path = os.path.join(base_dir, "tmqm_latentspace_kde_ood_scores_com.csv")
output_path = os.path.join(base_dir, "png_files", "error_vs_kde_ood_score.png")

# Load and merge data
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_kde = pd.read_csv(kde_path)

df = df_true.merge(df_pred, on="mol_id").merge(df_kde, on="mol_id")

# Compute absolute prediction error
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# Compute Pearson correlation
r_kde, pval_kde = pearsonr(df["abs_error"], df["KDE_OOD_Score"])

# Plot
plt.figure(figsize=(7, 5))
plt.scatter(df["KDE_OOD_Score"], df["abs_error"], alpha=0.6, s=20,
            label=f"r = {r_kde:.2f}, p = {pval_kde:.2e}")
plt.xlabel("KDE OOD Score (−log density)")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("KDE Score vs Prediction Error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ KDE plot saved to: {output_path}")