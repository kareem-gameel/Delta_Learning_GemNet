import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# STEP 1: Load latent space embeddings
tmqm_df = pd.read_parquet("../500_tmqm_500_qm9_predicted_embeddings.parquet")
qm9_df = pd.read_parquet("../500_qm9_train_embeddings.parquet")

tmqm_embeddings = np.vstack(tmqm_df["gemnet_emb_complete"])  # shape: (n_test, D)
qm9_embeddings = np.vstack(qm9_df["gemnet_emb_complete"])    # shape: (n_train, D)

# STEP 2: Fit NearestNeighbors on the **original high-dimensional space**
nn_hd = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn_hd.fit(qm9_embeddings)  # fit on train set

# STEP 3: For each test point, find the nearest neighbor in the training set
distances_hd, indices_hd = nn_hd.kneighbors(tmqm_embeddings)

# STEP 4: Store results in DataFrame with mol_id (if available)
df_hd_distances = pd.DataFrame({
    "mol_id": tmqm_df["id"],
    "NearestTrainIndex": indices_hd.flatten(),
    "LatentSpace_OOD_Distance": distances_hd.flatten()
})

# STEP 5: Save to CSV
df_hd_distances.to_csv("tmqm_latentspace_euclidean_distances_com.csv", index=False)

# OPTIONAL: Quick look at the most OOD-like molecules
print(df_hd_distances.sort_values("LatentSpace_OOD_Distance", ascending=False).head())