import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd

def get_umap_model(matrix: np.ndarray, random_seed: int):
    """Fit UMAP model on training data"""
    reducer = umap.UMAP(
        random_state=random_seed,
        metric='cosine'  # Keeping Euclidean for consistency
    )
    return reducer.fit(matrix)

# Load training set embeddings
train_embeddings = np.vstack(pd.read_parquet("totE_train_emb.parquet")["gemnet_emb_complete"])

# Load test (OOD) set embeddings
test_embeddings = np.vstack(pd.read_parquet("totE_ood_emb.parquet")["gemnet_emb_complete"])

# Fit UMAP only on training embeddings
umap_model = get_umap_model(train_embeddings, random_seed=42)

# Transform both training and test embeddings
train_coord = umap_model.transform(train_embeddings)
test_coord = umap_model.transform(test_embeddings)

# Create DataFrame
train_df = pd.DataFrame({'UMAP1': train_coord[:, 0], 'UMAP2': train_coord[:, 1], 'Dataset': 'Train'})
test_df = pd.DataFrame({'UMAP1': test_coord[:, 0], 'UMAP2': test_coord[:, 1], 'Dataset': 'OOD Test'})

plot_df = pd.concat([train_df, test_df], ignore_index=True)

# Plot
plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=plot_df, x='UMAP1', y='UMAP2', hue='Dataset',
    palette={'Train': 'teal', 'OOD Test': 'crimson'}, alpha=0.7
)
plt.title("UMAP of Train vs. OOD Data")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.legend(title="Dataset")
plt.tight_layout()
plt.savefig("totE_train_vs_ood_euc.png", dpi=300)
plt.show()
