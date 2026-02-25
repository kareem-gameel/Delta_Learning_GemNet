import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# === STEP 1: Load latent space embeddings ===
tmqm_df = pd.read_parquet("../500_tmqm_500_qm9_predicted_embeddings.parquet")
qm9_df = pd.read_parquet("../500_qm9_train_embeddings.parquet")

tmqm_embeddings = np.vstack(tmqm_df["gemnet_emb_complete"])  # shape: (n_test, D)
qm9_embeddings = np.vstack(qm9_df["gemnet_emb_complete"])    # shape: (n_train, D)

# === STEP 2: Set kNN parameters ===
k_neighbors = 1  # <--- You can change k here easily

# === STEP 3: Fit NearestNeighbors on the training embeddings ===
nn_model = NearestNeighbors(n_neighbors=k_neighbors, metric='cosine')
nn_model.fit(qm9_embeddings)

# === STEP 4: Find k nearest neighbors for each test point ===
distances_kNN, indices_kNN = nn_model.kneighbors(tmqm_embeddings)

# distances_kNN shape = (n_test, k_neighbors)

# === STEP 5: Calculate mean distance across the k nearest neighbors ===
mean_kNN_distance = distances_kNN.mean(axis=1)  # average distance to k neighbors

# === STEP 6: Save results in a DataFrame ===
df_knn_distances = pd.DataFrame({
    "mol_id": tmqm_df["id"],
    "LatentSpace_OOD_Distance": mean_kNN_distance
})

# === STEP 7: Save to CSV ===
output_path = "../tmqm_latentspace_cos_1nn.csv"
df_knn_distances.to_csv(output_path, index=False)

print(f"✅ Saved kNN mean distances to: {output_path}")

# OPTIONAL: Quick look
print(df_knn_distances.head())