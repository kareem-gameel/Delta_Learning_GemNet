import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import os

# === Load QM9 embeddings ===
qm9_df = pd.read_parquet("../500_qm9_train_embeddings.parquet")
qm9_embeddings = np.vstack(qm9_df["gemnet_emb_complete"])

# === Euclidean distances (exclude self by using n_neighbors=2) ===
nn_euc = NearestNeighbors(n_neighbors=2, metric='euclidean')
nn_euc.fit(qm9_embeddings)
dist_euc, ind_euc = nn_euc.kneighbors(qm9_embeddings)

# Skip the self-distance (0.0), take second closest
df_euc = pd.DataFrame({
    "mol_id": qm9_df["id"],
    "NearestNeighborIndex": ind_euc[:, 1],
    "LatentSpace_OOD_Distance": dist_euc[:, 1]
})
df_euc.to_csv("qm9_euclidean_distances.csv", index=False)
print("✅ Saved qm9_euclidean_distances_com.csv")

# === Cosine distances (same method) ===
nn_cos = NearestNeighbors(n_neighbors=2, metric='cosine')
nn_cos.fit(qm9_embeddings)
dist_cos, ind_cos = nn_cos.kneighbors(qm9_embeddings)

df_cos = pd.DataFrame({
    "mol_id": qm9_df["id"],
    "NearestNeighborIndex": ind_cos[:, 1],
    "LatentSpace_OOD_Distance": dist_cos[:, 1]
})
df_cos.to_csv("qm9_cosine_distances.csv", index=False)
print("✅ Saved qm9_cosine_distances.csv")