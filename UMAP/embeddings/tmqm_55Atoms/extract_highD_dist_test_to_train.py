import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# STEP 1: Load latent space embeddings
test_df = pd.read_parquet("tmqm55_test.parquet")
train_df = pd.read_parquet("tmqm55_train.parquet")

test_embeddings = np.vstack(test_df["gemnet_emb"])   # (n_test, D)
train_embeddings = np.vstack(train_df["gemnet_emb"]) # (n_train, D)

# STEP 2: Fit NearestNeighbors on the train set
nn_hd = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn_hd.fit(train_embeddings)

# STEP 3: Find nearest train neighbor for each test point
distances_hd, indices_hd = nn_hd.kneighbors(test_embeddings)

# STEP 4: Save distances to CSV
df_hd_distances = pd.DataFrame({
    "mol_id": test_df["mol_id"],
    "NearestTrainIndex": indices_hd.flatten(),
    "LatentSpace_OOD_Distance": distances_hd.flatten()
})
df_hd_distances.to_csv("cctba_euc_distances_mean.csv", index=False)

