import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import umap

# STEP 1: Load latent space embeddings
tmqm_df = pd.read_parquet("500_tmqm_500_qm9_predicted_embeddings.parquet")
qm9_df = pd.read_parquet("500_qm9_train_embeddings.parquet")

tmqm_embeddings = np.vstack(tmqm_df["gemnet_emb"])
qm9_embeddings = np.vstack(qm9_df["gemnet_emb"])

# STEP 2: Concatenate all embeddings for joint UMAP fitting
all_embeddings = np.vstack([tmqm_embeddings, qm9_embeddings])

# STEP 3: Apply UMAP on the combined dataset
reducer = umap.UMAP(random_state=42, metric='euclidean')
all_umap = reducer.fit_transform(all_embeddings)

# STEP 4: Separate UMAP embeddings
n_test = len(tmqm_embeddings)
n_train = len(qm9_embeddings)

umap_test = all_umap[:n_test]     # tmQM points in UMAP space
umap_train = all_umap[n_test:]    # QM9 points in UMAP space

# STEP 5: For each test point, find the nearest train point in UMAP space
nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn.fit(umap_train)
distances, indices = nn.kneighbors(umap_test)

# STEP 6: Store results in DataFrame with mol_id (if available)
df_distances = pd.DataFrame({
    "mol_id": tmqm_df["id"],
    "NearestTrainIndex": indices.flatten(),
    "UMAP_OOD_Distance": distances.flatten()
})

# STEP 7: Save to CSV
df_distances.to_csv("tmqm_umap_ood_distances.csv", index=False)

# OPTIONAL: Visual inspection
print(df_distances.sort_values("UMAP_OOD_Distance", ascending=False).head())