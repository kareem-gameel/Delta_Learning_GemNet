import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# === Paths ===
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
euc_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances_com.csv")
cos_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances_com.csv")
output_path = os.path.join(base_dir, "png_files", "heatmap_mae_std_real_axes.png")

# === Load data ===
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_euc = pd.read_csv(euc_path)
df_cos = pd.read_csv(cos_path)

# === Merge and rename ===
df = df_true.merge(df_pred, on="mol_id").merge(
    df_euc, on="mol_id"
).merge(
    df_cos, on="mol_id", suffixes=('', '_cos')
).rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# === Absolute error ===
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# === Binning ===
euc_bins = np.linspace(df["euclidean_distance"].min(), df["euclidean_distance"].max(), 16)
cos_bins = np.linspace(df["cosine_distance"].min(), df["cosine_distance"].max(), 16)

df["euc_bin"] = pd.cut(df["euclidean_distance"], bins=euc_bins, include_lowest=True)
df["cos_bin"] = pd.cut(df["cosine_distance"], bins=cos_bins, include_lowest=True)

# === Group by 2D bin and compute metrics ===
grouped = df.groupby(["cos_bin", "euc_bin"])["abs_error"]
mae = grouped.mean().unstack()
std = grouped.std().unstack()

# === Labels ===
euc_labels = [f"{round(i.left,1)}–{round(i.right,1)}" for i in mae.columns]
cos_labels = [f"{round(i.left,3)}–{round(i.right,3)}" for i in mae.index]

# === Plot ===
fig, axs = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)

sns.heatmap(mae, ax=axs[0], cmap="YlOrRd", cbar_kws={'label': 'MAE'},
            xticklabels=euc_labels, yticklabels=cos_labels, square=True)
axs[0].set_title("MAE Heatmap")
axs[0].set_xlabel("Euclidean Distance")
axs[0].set_ylabel("Cosine Distance")

sns.heatmap(std, ax=axs[1], cmap="YlGnBu", cbar_kws={'label': 'STD'},
            xticklabels=euc_labels, yticklabels=cos_labels, square=True)
axs[1].set_title("STD Heatmap")
axs[1].set_xlabel("Euclidean Distance")
axs[1].set_ylabel("Cosine Distance")

plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ Final heatmap with real axes saved to: {output_path}")