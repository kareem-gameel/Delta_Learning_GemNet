import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === Setup ===
save_dir = "comparison_plots"
os.makedirs(save_dir, exist_ok=True)
sns.set(style="whitegrid", font_scale=1.4)

# === Load Embedding IDs from Train Sets ===
deltaE_ids = pd.read_parquet("deltaE_embeddings/deltaE_mf_train_emb.parquet")["id"]
totE_ids = pd.read_parquet("totE_embeddings/totE_mf_train_emb.parquet")["id"]

# === Load Target CSVs ===
deltaE_targets = pd.read_csv("../../Original_Data/csv_files/tmqm_deltaE_qchem.csv")[["mol_id", "deltaE"]]
totE_targets = pd.read_csv("../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr_neutral.csv")[["mol_id", "reference_corrected_energy"]]

# === Filter to match IDs in embeddings ===
deltaE_targets = deltaE_targets[deltaE_targets["mol_id"].isin(deltaE_ids)].set_index("mol_id")
totE_targets = totE_targets[totE_targets["mol_id"].isin(totE_ids)].set_index("mol_id")

# === Build plotting DataFrame ===
df = pd.DataFrame({
    "Target Value": np.concatenate([deltaE_targets["deltaE"].values, totE_targets["reference_corrected_energy"].values]),
    "Model": ["ΔE"] * len(deltaE_targets) + ["totE"] * len(totE_targets)
})

# === Violin Plot ===
plt.figure(figsize=(7, 5))
sns.violinplot(x="Model", y="Target Value", data=df, inner="box", palette="muted", cut=0)
plt.title("Target Value Distribution (Train Set)")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "target_distribution_violin.png"), dpi=300)
plt.close()

# === Histogram ===
plt.figure(figsize=(8, 5))
sns.histplot(deltaE_targets["deltaE"].values, bins=100, kde=True, color="#4C72B0", label="ΔE", stat="density", alpha=0.6)
sns.histplot(totE_targets["reference_corrected_energy"].values, bins=100, kde=True, color="#DD8452", label="totE", stat="density", alpha=0.6)
plt.xlabel("Target Value")
plt.ylabel("Density")
plt.legend()
plt.title("Target Value Histogram (Train Set)")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "target_distribution_histogram.png"), dpi=300)
plt.close()