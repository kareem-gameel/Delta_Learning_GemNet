import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# STEP 1: Load latent space embeddings (using complete embeddings)
tmqm_df = pd.read_parquet("../500_tmqm_500_qm9_predicted_embeddings.parquet")
qm9_df = pd.read_parquet("../500_qm9_train_embeddings.parquet")

tmqm_embeddings = np.vstack(tmqm_df["gemnet_emb_complete"])  # shape: (n_test, D)
qm9_embeddings = np.vstack(qm9_df["gemnet_emb_complete"])    # shape: (n_train, D)

# STEP 2: Fit NearestNeighbors on the **original high-dimensional space**
k = 15  # number of neighbors to consider
nn_hd = NearestNeighbors(n_neighbors=k, metric='euclidean')
nn_hd.fit(qm9_embeddings)

# STEP 3: For each test point, find distances to k nearest neighbors in training set
distances_hd, indices_hd = nn_hd.kneighbors(tmqm_embeddings)

# STEP 4: Average distance to k neighbors = OOD score
avg_distances = distances_hd.mean(axis=1)

# STEP 5: Store results in DataFrame with mol_id
df_hd_distances = pd.DataFrame({
    "mol_id": tmqm_df["id"],
    "LatentSpace_OOD_Distance": avg_distances
})

# STEP 6: Save to CSV
df_hd_distances.to_csv("../tmqm_latentspace_avg_k15_euclidean_distances.csv", index=False)

# OPTIONAL: Peek at most OOD-like molecules
print(df_hd_distances.sort_values("LatentSpace_OOD_Distance", ascending=False).head())