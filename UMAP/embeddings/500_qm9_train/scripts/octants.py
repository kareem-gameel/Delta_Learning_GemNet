import pandas as pd
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Needed for 3D plotting

# === File Paths ===
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
euc_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances_com.csv")
cos_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances_com.csv")
kde_path = os.path.join(base_dir, "tmqm_latentspace_kde_ood_scores_com.csv")
output_3d_path = os.path.join(base_dir, "png_files", "3d_octants.png")
output_bar_path = os.path.join(base_dir, "png_files", "mae_per_octant.png")

# === Load and Merge Data ===
df = pd.read_csv(true_path)
df = df.merge(pd.read_csv(pred_path), on="mol_id")
df = df.merge(pd.read_csv(euc_path), on="mol_id", suffixes=('', '_euc'))
df = df.merge(pd.read_csv(cos_path), on="mol_id", suffixes=('', '_cos'))
df = df.merge(pd.read_csv(kde_path), on="mol_id")

# === Rename columns ===
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance",
    "KDE_OOD_Score": "kde_score"
})

# === Absolute Error ===
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# === Thresholds (can tune based on actual distribution) ===
euc_thr = 100
cos_thr = 0.05
kde_thr = df["kde_score"].quantile(0.99)

# === Octant Classification ===
def classify_3d(row):
    e = row["euclidean_distance"] > euc_thr
    c = row["cosine_distance"] > cos_thr
    k = row["kde_score"] > kde_thr
    return f"euc_{int(e)}|cos_{int(c)}|kde_{int(k)}"

df["OOD_Octant"] = df.apply(classify_3d, axis=1)

# === 3D Plot ===
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

colors = {
    "euc_0|cos_0|kde_0": "green",
    "euc_1|cos_0|kde_0": "blue",
    "euc_0|cos_1|kde_0": "orange",
    "euc_1|cos_1|kde_0": "red",
    "euc_0|cos_0|kde_1": "purple",
    "euc_1|cos_0|kde_1": "cyan",
    "euc_0|cos_1|kde_1": "magenta",
    "euc_1|cos_1|kde_1": "black"
}

for octant, group in df.groupby("OOD_Octant"):
    ax.scatter(group["euclidean_distance"], group["cosine_distance"], group["kde_score"],
               color=colors.get(octant, "gray"), label=f"{octant} (n={len(group)})", alpha=0.6, s=25)

ax.set_xlabel("Euclidean Distance")
ax.set_ylabel("Cosine Distance")
ax.set_zlabel("KDE OOD Score")
ax.set_title("3D OOD Classification by Euclidean, Cosine, and KDE")
ax.legend(loc='best', fontsize=8)
plt.tight_layout()
plt.savefig(output_3d_path, dpi=300)
plt.close()

# === MAE + STD Bar Plot per Octant ===
group_stats = df.groupby("OOD_Octant")["abs_error"].agg(["mean", "std", "count"]).sort_index()
group_stats = group_stats.rename(columns={"mean": "MAE", "std": "STD"})

plt.figure(figsize=(10, 5))
group_stats["MAE"].plot(kind="bar", yerr=group_stats["STD"], capsize=5, color="coral", edgecolor="black")
plt.title("Average Prediction Error per OOD Octant")
plt.ylabel("Mean Absolute Error (Ha)")
plt.xlabel("OOD Octant (Euclidean | Cosine | KDE)")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(output_bar_path, dpi=300)
plt.close()

print(f"✅ Saved 3D plot to: {output_3d_path}")
print(f"✅ Saved MAE bar plot to: {output_bar_path}")