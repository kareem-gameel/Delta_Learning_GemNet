import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd

def get_umap_coord(matrix: np.ndarray, random_seed: int):
    """Initialize and fit UMAP model on full data"""
    reducer = umap.UMAP(
        random_state=random_seed,
        metric='euclidean',
    )
    return reducer.fit_transform(matrix)  # Fit UMAP on full dataset

# Load embeddings
tmqm_embeddings = np.vstack(pd.read_parquet("500_tmqm_1000_predicted.parquet")["gemnet_emb"])
qm9_embeddings = np.vstack(pd.read_parquet("500_qm9_1000_predicted.parquet")["gemnet_emb"])

# Concatenate both datasets and run UMAP together
all_embeddings = np.vstack([tmqm_embeddings, qm9_embeddings])
coord = get_umap_coord(all_embeddings, random_seed=42)

# Create dataframe with labels
labels = ['tmQM'] * len(tmqm_embeddings) + ['QM9'] * len(qm9_embeddings)
plot_df = pd.DataFrame({
    'UMAP-1': coord[:, 0],
    'UMAP-2': coord[:, 1],
    'Dataset': labels
})

# Plot
plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=plot_df, x='UMAP-1', y='UMAP-2', hue='Dataset',
    palette={'tmQM': 'teal', 'QM9': 'crimson'}, alpha=0.7
)
plt.title("QM9+tmQM Concatenation")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.legend(title="Dataset")
plt.tight_layout()
plt.savefig("qm9_tmqm_by1000_concatenated.png", dpi=300)
plt.show()
