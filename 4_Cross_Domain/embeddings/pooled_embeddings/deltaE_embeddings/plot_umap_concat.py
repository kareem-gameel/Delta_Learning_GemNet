import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd

def get_umap_coord(matrix: np.ndarray, random_seed: int):
    """Initialize and fit UMAP model on full data"""
    reducer = umap.UMAP(
        random_state=random_seed,
        #n_neighbors=15,  # Better captures local structure
        #min_dist=0.3,    # Increased from default 0.1 for clearer clustering
        metric='euclidean'
    )
    return reducer.fit_transform(matrix)  # Fit UMAP on full dataset

# Load embeddings
train_embeddings = np.vstack(pd.read_parquet("deltaE_mf_train_emb.parquet")["gemnet_emb_complete"])
test_embeddings = np.vstack(pd.read_parquet("deltaE_mf_trained_qm9_predictions.parquet")["gemnet_emb_complete"])

# Concatenate both datasets and run UMAP together
all_embeddings = np.vstack([train_embeddings, test_embeddings])
coord = get_umap_coord(all_embeddings, random_seed=42)

# Create dataframe with labels
labels = ['Train'] * len(train_embeddings) + ['OOD Test'] * len(test_embeddings)
plot_df = pd.DataFrame({
    'UMAP-1': coord[:, 0],
    'UMAP-2': coord[:, 1],
    'Dataset': labels
})

# Plot
plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=plot_df, x='UMAP-1', y='UMAP-2', hue='Dataset',
    palette={'Train': 'teal', 'OOD Test': 'crimson'}, alpha=0.7
)
#plt.title("UMAP of Train + CCTBA Data")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.legend(title="Dataset")
plt.tight_layout()
plt.savefig("deltaE_mf_trained_qm9_predictions_euc_complete.png", dpi=300)
#plt.show()
