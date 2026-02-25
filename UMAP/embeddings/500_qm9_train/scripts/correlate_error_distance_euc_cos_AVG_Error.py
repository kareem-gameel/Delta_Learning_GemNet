import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import numpy as np

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
euc_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances_com.csv")
cos_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances_com.csv")
scatter_output = os.path.join(base_dir, "png_files", "error_vs_ood_distance_com.png")
bar_output = os.path.join(base_dir, "png_files", "binned_error_vs_ood_distance_com.png")

# Load data
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_euc = pd.read_csv(euc_path)
df_cos = pd.read_csv(cos_path)

# Merge and rename
df = df_true.merge(df_pred, on="mol_id").merge(
    df_euc, on="mol_id", suffixes=('', '_euc')
).merge(df_cos, on="mol_id", suffixes=('', '_cos'))

df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# Compute absolute prediction error
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# Pearson correlations
r_euc, pval_euc = pearsonr(df["abs_error"], df["euclidean_distance"])
r_cos, pval_cos = pearsonr(df["abs_error"], df["cosine_distance"])

# --- SCATTER PLOT ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(df["euclidean_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r={r_euc:.2f}, p={pval_euc:.2e}")
plt.xlabel("Euclidean Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Euclidean vs Error")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(df["cosine_distance"], df["abs_error"], alpha=0.6, s=20,
            label=f"r={r_cos:.2f}, p={pval_cos:.2e}")
plt.xlabel("Cosine Latent Distance")
plt.ylabel("Prediction Error (|ΔE_true - ΔE_pred|)")
plt.title("Cosine vs Error")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(scatter_output, dpi=300)
plt.show()
print(f"✅ Scatter plot saved to: {scatter_output}")

# === Binned Error vs Distance ===
import numpy as np

# Euclidean binning (e.g., 0–100, 100–200, ..., 800–900)
euc_bins = np.arange(0, df["euclidean_distance"].max() + 100, 100)
df["euc_bin"] = pd.cut(df["euclidean_distance"], bins=euc_bins)

euc_grouped = df.groupby("euc_bin")["abs_error"].mean().reset_index()
euc_grouped["bin_label"] = euc_grouped["euc_bin"].apply(lambda x: f"{int(x.left)}–{int(x.right)}")

# Cosine binning (e.g., 0–0.025, 0.025–0.05, ...)
cos_bins = np.arange(0, df["cosine_distance"].max() + 0.025, 0.025)
df["cos_bin"] = pd.cut(df["cosine_distance"], bins=cos_bins)

cos_grouped = df.groupby("cos_bin")["abs_error"].mean().reset_index()
cos_grouped["bin_label"] = cos_grouped["cos_bin"].apply(lambda x: f"{x.left:.3f}–{x.right:.3f}")

# === Plot side-by-side ===
fig, axs = plt.subplots(1, 2, figsize=(15, 5))

# Euclidean binned plot
axs[0].bar(euc_grouped["bin_label"], euc_grouped["abs_error"], color="steelblue")
axs[0].set_title("Binned Error vs Euclidean Distance")
axs[0].set_xlabel("Euclidean Distance Bin")
axs[0].set_ylabel("Average |ΔE_true - ΔE_pred|")
axs[0].tick_params(axis='x', rotation=45)

# Cosine binned plot
axs[1].bar(cos_grouped["bin_label"], cos_grouped["abs_error"], color="darkorange")
axs[1].set_title("Binned Error vs Cosine Distance")
axs[1].set_xlabel("Cosine Distance Bin")
axs[1].set_ylabel("Average |ΔE_true - ΔE_pred|")
axs[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("../png_files/error_vs_distance_bins_labeled.png", dpi=300)
plt.show()