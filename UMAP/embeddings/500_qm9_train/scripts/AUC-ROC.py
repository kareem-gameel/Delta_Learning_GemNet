import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# Load distances
tmqm_euc = pd.read_csv("../tmqm_latentspace_euclidean_distances_com.csv")
tmqm_cos = pd.read_csv("../tmqm_latentspace_cosine_distances_com.csv")
qm9_euc = pd.read_csv("../qm9_euclidean_distances_com.csv")
qm9_cos = pd.read_csv("../qm9_cosine_distances_com.csv")

# Rename for merging
tmqm_euc = tmqm_euc.rename(columns={"LatentSpace_OOD_Distance": "euclidean"})
tmqm_cos = tmqm_cos.rename(columns={"LatentSpace_OOD_Distance": "cosine"})
qm9_euc = qm9_euc.rename(columns={"LatentSpace_OOD_Distance": "euclidean"})
qm9_cos = qm9_cos.rename(columns={"LatentSpace_OOD_Distance": "cosine"})

# Merge each pair
tmqm = tmqm_euc.merge(tmqm_cos, on="mol_id")
qm9 = qm9_euc.merge(qm9_cos, on="mol_id")

# Label: 1 for OOD (tmqm), 0 for In-domain (qm9)
tmqm["label"] = 1
qm9["label"] = 0

# Combine into one dataframe
df_all = pd.concat([tmqm, qm9], ignore_index=True)
df_all["avg_distance"] = (df_all["euclidean"] + df_all["cosine"]) / 2

# Compute AUCs
auc_euc = roc_auc_score(df_all["label"], df_all["euclidean"])
auc_cos = roc_auc_score(df_all["label"], df_all["cosine"])
auc_avg = roc_auc_score(df_all["label"], df_all["avg_distance"])

print(f"✅ AUC-ROC Scores:")
print(f"  Euclidean Distance: {auc_euc:.4f}")
print(f"  Cosine Distance:    {auc_cos:.4f}")
print(f"  Avg Combo Score:    {auc_avg:.4f}")

# Optional plot (histograms)
plt.figure(figsize=(10, 4))
for i, col in enumerate(["euclidean", "cosine", "avg_distance"]):
    plt.subplot(1, 3, i+1)
    for label, group in df_all.groupby("label"):
        plt.hist(group[col], bins=40, alpha=0.5, label="tmQM" if label else "QM9", density=True)
    plt.title(f"{col.title()} Dist")
    plt.xlabel("Distance")
    plt.ylabel("Density")
    plt.legend()
plt.tight_layout()
plt.savefig("distance_auc_distributions.png", dpi=300)
plt.show()