import numpy as np
import pandas as pd
import os
# Re-import plotting libraries needed for analysis
import matplotlib.pyplot as plt
import seaborn as sns
# Note: No need for sklearn.neighbors here if distances are pre-calculated

# --- Configuration ---
# Paths to necessary data
BASE_DIR = os.path.dirname(os.path.dirname(__file__)) # Adjust if needed

# TMQM Data (Test Set OOD relative to QM9)
tmqm_true_path = os.path.join(BASE_DIR, "500_tmqm_deltaE_true.csv")
tmqm_pred_path = os.path.join(BASE_DIR, "500_tmqm_deltaE_predicted.csv")
# Paths to TMQM distances calculated relative to QM9 using COMPLETE embeddings
tmqm_euc_path = os.path.join(BASE_DIR, "tmqm_latentspace_euclidean_distances_com.csv")
tmqm_cos_path = os.path.join(BASE_DIR, "tmqm_latentspace_cosine_distances_com.csv")

# Output path for the plot
output_path = os.path.join(BASE_DIR, "png_files", "tmqm_relative_ood_types_vs_error.png")

EMBEDDING_TYPE_NAME = "Complete Embeddings" # For plot titles etc.

# --- Load Required Data for TMQM Analysis ---
print("--- Loading TMQM Data ---")
try:
    df_true = pd.read_csv(tmqm_true_path)
    df_pred = pd.read_csv(tmqm_pred_path)
    df_euc = pd.read_csv(tmqm_euc_path) # TMQM distances vs QM9 (Euclidean)
    df_cos = pd.read_csv(tmqm_cos_path) # TMQM distances vs QM9 (Cosine)
except Exception as e:
    print(f"Error loading necessary TMQM data files: {e}")
    exit()

# === Merge TMQM data ===
print("Merging TMQM data...")
df = df_true.merge(df_pred, on="mol_id").merge(
    df_euc, on="mol_id", suffixes=('', '_euc') # Add suffix if column name overlaps
).merge(
    df_cos, on="mol_id", suffixes=('', '_cos') # Add suffix if column name overlaps
)

# === Rename distance columns if they are generic ===
# Adjust 'LatentSpace_OOD_Distance*' if your CSVs have different column names
df = df.rename(columns={
    "LatentSpace_OOD_Distance": "euclidean_distance",
    "LatentSpace_OOD_Distance_cos": "cosine_distance" # Example if suffix added
})
# If no suffix was added during merge because names were unique:
if "LatentSpace_OOD_Distance" in df.columns and "euclidean_distance" not in df.columns:
     df = df.rename(columns={"LatentSpace_OOD_Distance": "euclidean_distance"})
if "LatentSpace_OOD_Distance" in df.columns and "cosine_distance" not in df.columns: # Check a unique name if needed
     df = df.rename(columns={"LatentSpace_OOD_Distance_from_cos_file": "cosine_distance"}) # Adjust if needed

# Verify columns exist
if "euclidean_distance" not in df.columns or "cosine_distance" not in df.columns:
    raise ValueError("Could not find 'euclidean_distance' and 'cosine_distance' columns after merge/rename.")


# === Compute absolute prediction error ===
df["abs_error"] = (df["deltaE"] - df["predicted_deltaE"]).abs()

# === Compute MEDIAN thresholds FROM TMQM distances ===
# Calculate thresholds based on the distribution within the tmQM set itself
euc_thr_tmqm = df["euclidean_distance"].median()
cos_thr_tmqm = df["cosine_distance"].median()
print(f"📊 Using TMQM median thresholds: euc_median = {euc_thr_tmqm:.4f}, cos_median = {cos_thr_tmqm:.4f}")

# === Normalize Euclidean distance (for plotting) ===
# Note: Normalizing based on tmqm data range for consistent plot scale
euc_min_tmqm = df["euclidean_distance"].min()
euc_max_tmqm = df["euclidean_distance"].max()
# Avoid division by zero if all values are the same (unlikely for distances)
if euc_max_tmqm > euc_min_tmqm:
    df["euclidean_norm"] = (df["euclidean_distance"] - euc_min_tmqm) / (euc_max_tmqm - euc_min_tmqm)
    # Normalize the threshold for plotting
    euc_thr_tmqm_norm = (euc_thr_tmqm - euc_min_tmqm) / (euc_max_tmqm - euc_min_tmqm)
else:
    df["euclidean_norm"] = 0.5 # Assign a default value if range is zero
    euc_thr_tmqm_norm = 0.5
    print("Warning: Euclidean distance range is zero, normalization may not be meaningful.")


# === Classify OOD Type based on TMQM Medians ===
def classify_relative(row):
    # Check if distances are above the respective TMQM medians
    euc_is_high = row["euclidean_distance"] > euc_thr_tmqm
    cos_is_high = row["cosine_distance"] > cos_thr_tmqm

    if not euc_is_high and not cos_is_high:
        # Below both medians: Relatively "closer" or "more typical" OOD point
        return "Relatively Low Euc / Low Cos"
    elif euc_is_high and not cos_is_high:
        # Above Euc median only: Primarily OOD in scale/magnitude relative to others
        return "Relatively High Euc / Low Cos"
    elif not euc_is_high and cos_is_high:
        # Above Cos median only: Primarily OOD in direction relative to others
        return "Relatively Low Euc / High Cos"
    else: # High Euc and High Cos
        # Above both medians: Most dissimilar relative to others
        return "Relatively High Euc / High Cos"

df["OOD_Type_Relative"] = df.apply(classify_relative, axis=1)

# === Group Statistics ===
print("\n--- Error Statistics by Relative OOD Type ---")
# Define order for consistent plotting
order = [
    "Relatively Low Euc / Low Cos",
    "Relatively High Euc / Low Cos",
    "Relatively Low Euc / High Cos",
    "Relatively High Euc / High Cos"
]
group_stats = df.groupby("OOD_Type_Relative")["abs_error"].agg(["mean", "std", "count"]).reindex(order)
group_stats = group_stats.rename(columns={"mean": "MAE", "std": "STD", "count": "n"})
# Fill missing categories with 0 if any category has no points (unlikely with medians unless data is small/skewed)
group_stats = group_stats.fillna(0)
print(group_stats)

# === PLOT ===
print("\nGenerating plot...")
fig, axs = plt.subplots(1, 2, figsize=(16, 6)) # Adjusted figsize slightly

# LEFT: OOD relative classification plot
colors = {
    "Relatively Low Euc / Low Cos": "green",
    "Relatively High Euc / Low Cos": "blue",
    "Relatively Low Euc / High Cos": "orange",
    "Relatively High Euc / High Cos": "red"
}
category_counts = df["OOD_Type_Relative"].value_counts()

for ood_type, group in df.groupby("OOD_Type_Relative"):
    count = category_counts.get(ood_type, 0)
    axs[0].scatter(group["euclidean_norm"], group["cosine_distance"],
                   c=colors[ood_type], label=f"{ood_type} (n={count})",
                   alpha=0.6, s=30)

# Add median threshold lines
axs[0].axvline(euc_thr_tmqm_norm, linestyle='--', color='gray', label=f'Euc Median ({euc_thr_tmqm:.2f})')
axs[0].axhline(cos_thr_tmqm, linestyle='--', color='gray', label=f'Cos Median ({cos_thr_tmqm:.3f})')

axs[0].set_xlabel(f"Normalized Euclidean Distance ({EMBEDDING_TYPE_NAME})")
axs[0].set_ylabel(f"Cosine Distance ({EMBEDDING_TYPE_NAME})")
axs[0].set_title("TMQM OOD Type Classification (Relative to Medians)")
axs[0].legend(fontsize='small')
axs[0].grid(True)

# RIGHT: MAE/STD bar plot
ax_bar = axs[1]
# Ensure plotting uses the reindexed data to maintain order
group_stats[["MAE", "STD"]].plot(kind="bar", ax=ax_bar, color=["steelblue", "orange"], rot=25, width=0.8) # Increased width slightly
ax_bar.set_ylabel("Error (Ha)")
ax_bar.set_title("Prediction Error by Relative OOD Type")
ax_bar.grid(axis="y", linestyle='--', alpha=0.7)
ax_bar.set_xticklabels(ax_bar.get_xticklabels(), ha='right') # Improve label alignment

# Annotate bars
for i, (index, row) in enumerate(group_stats.iterrows()):
    mae_val = row["MAE"]
    std_val = row["STD"]
    n_val = int(row["n"])
    if n_val > 0: # Only annotate if category exists
        # Annotate MAE bar (index i - width/4 for blue bar)
        ax_bar.text(i - 0.2, mae_val + 0.01, f"{mae_val:.3f}", color='black', ha='center', size=9)
        # Annotate STD bar (index i + width/4 for orange bar)
        ax_bar.text(i + 0.2, std_val + 0.01, f"{std_val:.3f}", color='black', ha='center', size=9)

ax_bar.legend(["Mean Abs Error (MAE)", "Std Dev (STD)"])


plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # Adjust layout to prevent title overlap
plt.suptitle(f"Analysis using {EMBEDDING_TYPE_NAME}", fontsize=14, y=0.99)
plt.savefig(output_path, dpi=300)
plt.show()
print(f"✅ Combined plot saved to: {output_path}")