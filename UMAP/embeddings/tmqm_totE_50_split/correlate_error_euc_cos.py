import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# === Paths ===
error_path = os.path.join("test_pairwise_error.csv")
euc_path = os.path.join("test_euclidean_distances_com.csv")
cos_path = os.path.join("test_cosine_distances_com.csv")
output_path = os.path.join("error_vs_ood_distance_com.png")

# === Load Data ===
df_error = pd.read_csv(error_path)
df_euc = pd.read_csv(euc_path)
df_cos = pd.read_csv(cos_path)

# === Merge all on mol_id ===
df = df_error.merge(df_euc, on="mol_id", suffixes=('', '_euc')).merge(
    df_cos, on="mol_id", suffixes=('', '_cos')
)

# === Rename distance columns ===
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# === Compute Correlations ===
r_euc, pval_euc = pearsonr(df["abs_error"], df["euclidean_distance"])
r_cos, pval_cos = pearsonr(df["abs_error"], df["cosine_distance"])

# === Plot ===
plt.figure(figsize=(12, 5))

# Euclidean subplot
plt.subplot(1, 2, 1)
plt.scatter(df["euclidean_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r = {r_euc:.2f}, p = {pval_euc:.2e}")
plt.xlabel("Euclidean Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Euclidean Distance vs Prediction Error")
plt.legend()
plt.grid(True)

# Cosine subplot
plt.subplot(1, 2, 2)
plt.scatter(df["cosine_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r = {r_cos:.2f}, p = {pval_cos:.2e}")
plt.xlabel("Cosine Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Cosine Distance vs Prediction Error")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ Plot saved to: {output_path}")