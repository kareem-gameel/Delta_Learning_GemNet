import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# === Load your GemNet embeddings from train set ===
train_df = pd.read_parquet("tmqm55_train.parquet")
train_embeddings = np.vstack(train_df["gemnet_emb_concatAtoms"])

# === Euclidean distances (2nd nearest neighbor avoids self) ===
nn_euc = NearestNeighbors(n_neighbors=2, metric='euclidean')
nn_euc.fit(train_embeddings)
dist_euc, ind_euc = nn_euc.kneighbors(train_embeddings)

df_euc = pd.DataFrame({
    "mol_id": train_df["mol_id"],
    "NearestNeighborIndex": ind_euc[:, 1],
    "LatentSpace_OOD_Distance": dist_euc[:, 1]
})
df_euc.to_csv("train_euc_distances_concat.csv", index=False)

# === Cosine distances ===
nn_cos = NearestNeighbors(n_neighbors=2, metric='cosine')
nn_cos.fit(train_embeddings)
dist_cos, ind_cos = nn_cos.kneighbors(train_embeddings)

df_cos = pd.DataFrame({
    "mol_id": train_df["mol_id"],
    "NearestNeighborIndex": ind_cos[:, 1],
    "LatentSpace_OOD_Distance": dist_cos[:, 1]
})
df_cos.to_csv("train_cosine_distances_concat.csv", index=False)
