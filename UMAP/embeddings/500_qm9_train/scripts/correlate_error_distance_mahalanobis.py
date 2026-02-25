import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
maha_path = os.path.join(base_dir, "tmqm_latentspace_mahalanobis_distances.csv")
output_path = os.path.join(base_dir, "png_files", "error_vs_mahalanobis_distance.png")

# Load and merge data
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_maha = pd.read_csv(maha_path)

df = df_true.merge(df_pred, on="mol_id").merge(df_maha, on="mol_id")

# Compute absolute prediction error
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# Rename distance column
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "mahalanobis_distance"
})

# Compute Pearson correlation
r_maha, pval_maha = pearsonr(df["abs_error"], df["mahalanobis_distance"])

# Plot
plt.figure(figsize=(7, 5))
plt.scatter(df["mahalanobis_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r = {r_maha:.2f}, p = {pval_maha:.2e}")
plt.xlabel("Mahalanobis Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Mahalanobis Distance vs Prediction Error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ Plot saved to: {output_path}")