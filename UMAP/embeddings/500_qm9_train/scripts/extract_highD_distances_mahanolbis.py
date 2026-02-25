import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# STEP 1: Load latent space embeddings
tmqm_df = pd.read_parquet("../500_tmqm_500_qm9_predicted_embeddings.parquet")
qm9_df = pd.read_parquet("../500_qm9_train_embeddings.parquet")

tmqm_embeddings = np.vstack(tmqm_df["gemnet_emb_complete"])  # shape: (n_test, D)
qm9_embeddings = np.vstack(qm9_df["gemnet_emb_complete"])    # shape: (n_train, D)

# STEP 2: Compute inverse covariance matrix of training embeddings
cov = np.cov(qm9_embeddings, rowvar=False)
VI = np.linalg.pinv(cov)

# STEP 3: Fit NearestNeighbors with Mahalanobis + VI
nn_hd = NearestNeighbors(n_neighbors=1, metric='mahalanobis', metric_params={'VI': VI})
nn_hd.fit(qm9_embeddings)
print("Feature variances:", np.var(qm9_embeddings, axis=0))


# STEP 4: For each test point, find the nearest neighbor in the training set
distances_hd, indices_hd = nn_hd.kneighbors(tmqm_embeddings)

# STEP 5: Save distances
df_hd_distances = pd.DataFrame({
    "mol_id": tmqm_df["id"],
    "NearestTrainIndex": indices_hd.flatten(),
    "LatentSpace_OOD_Distance": distances_hd.flatten()
})


df_hd_distances.to_csv("tmqm_latentspace_mahalanobis_distances_com.csv", index=False)
print(df_hd_distances.sort_values("LatentSpace_OOD_Distance", ascending=False).head())