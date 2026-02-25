import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity

# STEP 1: Load latent space embeddings
tmqm_df = pd.read_parquet("../500_tmqm_500_qm9_predicted_embeddings.parquet")
qm9_df = pd.read_parquet("../500_qm9_train_embeddings.parquet")

tmqm_embeddings = np.vstack(tmqm_df["gemnet_emb_complete"])  # shape: (n_test, D)
qm9_embeddings = np.vstack(qm9_df["gemnet_emb_complete"])    # shape: (n_train, D)

# STEP 2: Fit Kernel Density Estimator on training embeddings
kde = KernelDensity(kernel='gaussian', bandwidth=1.0)  # You can tune bandwidth
kde.fit(qm9_embeddings)


# STEP 3: Evaluate density for each test point
log_density = kde.score_samples(tmqm_embeddings)  # Log probability density
print(log_density[:10])
ood_score = -log_density  # Lower density → higher OOD-ness

# STEP 4: Save KDE-based OOD scores
df_kde = pd.DataFrame({
    "mol_id": tmqm_df["id"],
    "KDE_OOD_Score": ood_score
})

df_kde.to_csv("tmqm_latentspace_kde_ood_scores_com.csv", index=False)
print(df_kde.sort_values("KDE_OOD_Score", ascending=False).head())