import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import numpy as np

# === Paths ===
error_path = "tmqm55_test_errors.csv"
euc_path = "test_euc_distances_concat.csv"
cos_path = "test_cosine_distances_concat.csv"
train_euc_path = "train_euc_distances_concat.csv"
train_cos_path = "train_cosine_distances_concat.csv"
output_path = "error_vs_ood_distance_concat.png"

# === Load Data ===
df_error = pd.read_csv(error_path)
df_euc = pd.read_csv(euc_path)
df_cos = pd.read_csv(cos_path)
df_train_cos = pd.read_csv(train_cos_path)
df_train_euc = pd.read_csv(train_euc_path)

# === Merge all on mol_id ===
df = df_error.merge(df_euc[["mol_id", "LatentSpace_OOD_Distance"]], on="mol_id", suffixes=('', '_euc'))
df = df.merge(df_cos[["mol_id", "LatentSpace_OOD_Distance"]], on="mol_id", suffixes=('', '_cos'))

# === Rename distance columns ===
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# === Compute Correlations ===
r_euc, pval_euc = pearsonr(df["abs_error"], df["euclidean_distance"])
r_cos, pval_cos = pearsonr(df["abs_error"], df["cosine_distance"])

# === Compute thresholds from training tmqm_xtb_distributions ===
thr_euc = np.percentile(df_train_euc["LatentSpace_OOD_Distance"], 99)
thr_cos = np.percentile(df_train_cos["LatentSpace_OOD_Distance"], 99)

# === Plot ===
plt.figure(figsize=(12, 5))

# Euclidean subplot
plt.subplot(1, 2, 1)
plt.scatter(df["euclidean_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r = {r_euc:.2f}, p = {pval_euc:.2e}")
plt.axvline(x=thr_euc, color="red", linestyle="--", linewidth=2, label=f"99th percentile = {thr_euc:.3f}")
plt.xlabel("Euclidean Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Euclidean Distance vs Prediction Error")
plt.legend()
plt.grid(True)

# Cosine subplot
plt.subplot(1, 2, 2)
plt.scatter(df["cosine_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r = {r_cos:.2f}, p = {pval_cos:.2e}")
plt.axvline(x=thr_cos, color="red", linestyle="--", linewidth=2, label=f"99th percentile = {thr_cos:.3f}")
plt.xlabel("Cosine Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Cosine Distance vs Prediction Error")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ Plot saved to: {output_path}")