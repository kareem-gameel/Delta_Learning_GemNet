import pandas as pd
import os
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import numpy as np

# === Paths ===
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
euc_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances_com.csv")
cos_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances_com.csv")
qm9_euc_path = os.path.join(base_dir, "qm9_euclidean_distances_com.csv")
qm9_cos_path = os.path.join(base_dir, "qm9_cosine_distances_com.csv")
output_path = os.path.join(base_dir, "png_files", "ood_class_and_barplot.png")

# === Load data ===
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_euc = pd.read_csv(euc_path)
df_cos = pd.read_csv(cos_path)
qm9_euc = pd.read_csv(qm9_euc_path)
qm9_cos = pd.read_csv(qm9_cos_path)

# === Merge TMQM data ===
df = df_true.merge(df_pred, on="mol_id").merge(
    df_euc, on="mol_id", suffixes=('', '_euc')
).merge(
    df_cos, on="mol_id", suffixes=('', '_cos')
)

# === Rename columns ===
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance"
})

# === Normalize Euclidean distance ===
euc_min = df["euclidean_distance"].min()
euc_max = df["euclidean_distance"].max()
df["euclidean_norm"] = (df["euclidean_distance"] - euc_min) / (euc_max - euc_min)

# === Compute absolute prediction error ===
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# === Compute thresholds from QM9 training distances ===
euc_thr = np.percentile(qm9_euc["LatentSpace_OOD_Distance"], 99)
cos_thr = np.percentile(qm9_cos["LatentSpace_OOD_Distance"], 99)
print(f"📊 Using thresholds: euc_thr = {euc_thr:.4f}, cos_thr = {cos_thr:.4f}")

# === Classify OOD Type ===
def classify(row):
    if row["euclidean_distance"] <= euc_thr and row["cosine_distance"] <= cos_thr:
        return "In-Distribution"
    elif row["euclidean_distance"] > euc_thr and row["cosine_distance"] <= cos_thr:
        return "OOD-Scale"
    elif row["euclidean_distance"] <= euc_thr and row["cosine_distance"] > cos_thr:
        return "OOD-Direction"
    else:
        return "OOD-Both"

df["OOD_Type"] = df.apply(classify, axis=1)

# === Group Statistics ===
order = ["In-Distribution", "OOD-Scale", "OOD-Direction", "OOD-Both"]
group_stats = df.groupby("OOD_Type")["abs_error"].agg(["mean", "std", "count"]).reindex(order)
group_stats = group_stats.rename(columns={"mean": "MAE", "std": "STD", "count": "n"})
print(group_stats)

# === PLOT ===
fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# LEFT: OOD classification plot
colors = {
    "In-Distribution": "green",
    "OOD-Scale": "blue",
    "OOD-Direction": "orange",
    "OOD-Both": "red"
}
for ood_type, group in df.groupby("OOD_Type"):
    axs[0].scatter(group["euclidean_norm"], group["cosine_distance"],
                   c=colors[ood_type], label=f"{ood_type} (n={len(group)})",
                   alpha=0.6, s=30)
axs[0].axvline((euc_thr - euc_min) / (euc_max - euc_min), linestyle='--', color='gray')
axs[0].axhline(cos_thr, linestyle='--', color='gray')
axs[0].set_xlabel("Normalized Euclidean Distance")
axs[0].set_ylabel("Cosine Distance")
axs[0].set_title("OOD-Type Classification")
axs[0].legend()
axs[0].grid(True)

# RIGHT: MAE/STD bar plot
ax_bar = axs[1]
bars = group_stats[["MAE", "STD"]].plot(kind="bar", ax=ax_bar, color=["steelblue", "orange"], rot=15)
ax_bar.set_ylabel("Error (Ha)")
ax_bar.set_title("Prediction Error by OOD Type")
ax_bar.grid(axis="y")

# Annotate bars
for i, (index, row) in enumerate(group_stats.iterrows()):
    mae_val = row["MAE"]
    std_val = row["STD"]
    ax_bar.text(i - 0.2, mae_val + 0.005, f"{mae_val:.2f}", color='black', ha='center')
    ax_bar.text(i + 0.2, std_val + 0.005, f"{std_val:.2f}", color='black', ha='center')

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()
print(f"✅ Combined plot saved to: {output_path}")