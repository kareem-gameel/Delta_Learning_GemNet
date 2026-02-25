import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

# STEP 1: Load latent space embeddings
test_df = pd.read_parquet("test_embeddings.parquet")
train_df = pd.read_parquet("train_embeddings.parquet")

test_embeddings = np.vstack(test_df["gemnet_emb_complete"])   # (n_test, D)
train_embeddings = np.vstack(train_df["gemnet_emb_complete"]) # (n_train, D)

# STEP 2: Fit NearestNeighbors on the train set
nn_hd = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn_hd.fit(train_embeddings)

# STEP 3: Find nearest train neighbor for each test point with tqdm
distances = []
indices = []
for test_vec in tqdm(test_embeddings, desc="Computing cosine distances"):
    dist, idx = nn_hd.kneighbors(test_vec.reshape(1, -1))
    distances.append(dist.item())
    indices.append(idx.item())

# STEP 4: Save distances to CSV
df_hd_distances = pd.DataFrame({
    "mol_id": test_df["id"],
    "NearestTrainIndex": indices,
    "LatentSpace_OOD_Distance": distances
})
df_hd_distances.to_csv("test_euclidean_distances_com.csv", index=False)