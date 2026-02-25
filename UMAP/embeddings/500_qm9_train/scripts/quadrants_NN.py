import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
euc_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances_com.csv")
cos_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances_com.csv")
output_path = os.path.join(base_dir, "png_files", "ood_class_and_barplot.png")

# Load data
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_euc = pd.read_csv(euc_path)
df_cos = pd.read_csv(cos_path)

# Merge
df = df_true.merge(df_pred, on="mol_id").merge(
    df_euc, on="mol_id", suffixes=('', '_euc')
).merge(
    df_cos, on="mol_id", suffixes=('', '_cos')
)

# Rename
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# Compute absolute error
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# Classification thresholds
euc_thr = df["euclidean_distance"].median()
cos_thr = df["cosine_distance"].median()

# Classify based on distance thresholds
def classify(row):
    if row["euclidean_distance"] <= euc_thr and row["cosine_distance"] <= cos_thr:
        return "Low Euc, Low Cos"
    elif row["euclidean_distance"] > euc_thr and row["cosine_distance"] <= cos_thr:
        return "High Euc, Low Cos"
    elif row["euclidean_distance"] <= euc_thr and row["cosine_distance"] > cos_thr:
        return "Low Euc, High Cos"
    else:
        return "High Euc, High Cos"

df["OOD_Type"] = df.apply(classify, axis=1)

# Group statistics
order = ["Low Euc, Low Cos", "High Euc, Low Cos", "Low Euc, High Cos", "High Euc, High Cos"]
group_stats = df.groupby("OOD_Type")["abs_error"].agg(["mean", "std", "count"]).reindex(order)
group_stats = group_stats.rename(columns={"mean": "MAE", "std": "STD", "count": "n"})
print(group_stats)

# === COMBINED PLOTS SIDE BY SIDE ===
fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# Left: OOD scatter
colors = {
    "Low Euc, Low Cos": "green",
    "High Euc, Low Cos": "blue",
    "Low Euc, High Cos": "orange",
    "High Euc, High Cos": "red"
}
for ood_type, group in df.groupby("OOD_Type"):
    axs[0].scatter(group["euclidean_distance"], group["cosine_distance"],
                   c=colors[ood_type], label=f"{ood_type} (n={len(group)})",
                   alpha=0.6, s=30)
axs[0].axvline(euc_thr, linestyle='--', color='gray')
axs[0].axhline(cos_thr, linestyle='--', color='gray')
axs[0].set_xlabel("Euclidean Distance")
axs[0].set_ylabel("Cosine Distance")
axs[0].set_title("OOD Type Classification by Distance")
axs[0].legend()
axs[0].grid(True)

# Right: MAE bar chart only
ax_bar = axs[1]
# Plot only MAE column
bars = group_stats[["MAE"]].plot(kind="bar", ax=ax_bar, color=["steelblue"], rot=15)
ax_bar.set_ylabel("MAE (Ha)")
ax_bar.set_title("Prediction MAE by OOD Type")
ax_bar.grid(axis="y")

# Annotate MAE bars
for i, (index, row) in enumerate(group_stats.iterrows()):
    mae_val = row["MAE"]
    ax_bar.text(i, mae_val + 0.001, f"{mae_val:.4f}", color='black', ha='center')

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()
print(f"✅ Combined plot saved to: {output_path}")