import pandas as pd
import os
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

# === Merge Data ===
df = df_error.merge(df_euc, on="mol_id", suffixes=('', '_euc')).merge(
    df_cos, on="mol_id", suffixes=('', '_cos')
)

# === Rename Distance Columns ===
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# === Define Thresholds ===
euc_thr = df["euclidean_distance"].median()
cos_thr = df["cosine_distance"].median()

# === Classification Based on Thresholds ===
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

# === Group statistics ===
order = ["Low Euc, Low Cos", "High Euc, Low Cos", "Low Euc, High Cos", "High Euc, High Cos"]
group_stats = df.groupby("OOD_Type")["abs_error"].agg(["mean", "std", "count"]).reindex(order)
group_stats = group_stats.rename(columns={"mean": "MAE", "std": "STD", "count": "n"})
print(group_stats)

# === COMBINED PLOTS SIDE BY SIDE ===
fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# Left: OOD scatter plot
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
axs[0].set_xlabel("Euclidean NN Distance")
axs[0].set_ylabel("Cosine NN Distance")
axs[0].set_title("OOD Type Classification by Distance")
axs[0].legend()
axs[0].grid(True)

# Right: MAE bar chart only
ax_bar = axs[1]
# Plot only MAE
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

print(f"✅ Combined OOD plot saved to: {output_path}")