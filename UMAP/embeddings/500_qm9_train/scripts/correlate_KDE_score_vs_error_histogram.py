import pandas as pd
import os
import matplotlib.pyplot as plt

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
true_path = os.path.join(base_dir, "500_tmqm_deltaE_true.csv")
pred_path = os.path.join(base_dir, "500_tmqm_deltaE_predicted.csv")
kde_path = os.path.join(base_dir, "tmqm_latentspace_kde_ood_scores_com.csv")
output_path = os.path.join(base_dir, "png_files", "binned_kde_score_vs_error.png")

# Load and merge data
df_true = pd.read_csv(true_path)
df_pred = pd.read_csv(pred_path)
df_kde = pd.read_csv(kde_path)

df = df_true.merge(df_pred, on="mol_id").merge(df_kde, on="mol_id")

# Compute absolute prediction error
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# Bin KDE scores
n_bins = 15
df["kde_bin"] = pd.qcut(df["KDE_OOD_Score"], q=n_bins, duplicates='drop')

# Group by bin and compute MAE
bin_stats = df.groupby("kde_bin")["abs_error"].mean().reset_index()
bin_stats.columns = ["KDE_Bin", "MAE"]

# Plot
plt.figure(figsize=(10, 5))
plt.bar(range(len(bin_stats)), bin_stats["MAE"], color="skyblue", edgecolor="black")
plt.xticks(range(len(bin_stats)), [f"{int(i.left):,}–{int(i.right):,}" for i in bin_stats["KDE_Bin"]], rotation=45, ha='right')
plt.xlabel("KDE OOD Score Bins (−log density)")
plt.ylabel("Average Prediction Error (MAE)")
plt.title("Binned KDE OOD Score vs. Prediction Error")
plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print(f"✅ Binned KDE plot saved to: {output_path}")