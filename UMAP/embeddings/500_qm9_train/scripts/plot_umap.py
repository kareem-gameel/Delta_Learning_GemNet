import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd
from scipy.stats import gaussian_kde

'''
def get_umap_coord(matrix: np.ndarray, random_seed: int):
    """Fit UMAP on the training set embeddings."""
    reducer = umap.UMAP(
        random_state=random_seed,
        n_neighbors=15,  # Better captures local structure
        min_dist=0.3,    # Increased for clearer clustering
        metric='euclidean'  # Matching the double UMAP script
    )
    return reducer.fit_transform(matrix)
'''
def get_umap_coord(matrix: np.ndarray, random_seed: int):
    """Fit UMAP on the training set embeddings."""
    reducer = umap.UMAP(
        random_state=random_seed,
        metric='euclidean'  # Matching the double UMAP script
    )
    return reducer.fit_transform(matrix)

# Load training set embeddings
train_embeddings = np.vstack(pd.read_parquet("../500_qm9_train_embeddings.parquet")["gemnet_emb_complete"])

# Compute UMAP coordinates
train_coord = get_umap_coord(train_embeddings, random_seed=42)

# Create DataFrame with local density estimates
plot_df = pd.DataFrame({
    'UMAP1': train_coord[:, 0],
    'UMAP2': train_coord[:, 1],
    'Density': gaussian_kde(train_coord.T)(train_coord.T)  # Kernel density estimation
})

# Visualization
plt.figure(figsize=(10, 8))
sc = sns.scatterplot(
    data=plot_df,
    x='UMAP1',
    y='UMAP2',
    hue='Density',  # Color points based on local density
    palette='viridis',
    s=40,
    alpha=0.8,
    edgecolor='w',
    linewidth=0.3,
    marker='o'
)

# Remove legend (colorbar replaces it)
sc.legend_.remove()

# Annotation and formatting
plt.title(r'QM9 500 Molecules Training Embedding (euclidean)', fontsize=16, pad=20)
plt.xlabel('UMAP Dimension 1', fontsize=14)
plt.ylabel('UMAP Dimension 2', fontsize=14)

# Add colorbar for density
cbar = plt.colorbar(sc.collections[0])
cbar.set_label('Local Density', rotation=270, labelpad=20, fontsize=12)

# Grid and styling adjustments
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
sns.despine(left=False, bottom=False)  # Keep axes but clean up

plt.tight_layout()
plt.savefig("500_qm9_train_umap_com.png", dpi=300, bbox_inches='tight')
plt.show()
