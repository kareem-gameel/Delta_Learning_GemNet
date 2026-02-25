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
train_embeddings = np.vstack(pd.read_parquet("1000_qm_tmqm_train.parquet")["gemnet_emb"])

# Load test (OOD) set embeddings
test_embeddings = np.vstack(pd.read_parquet("500_tmqm_1000_predicted.parquet")["gemnet_emb"])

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
    data=plot_df[plot_df['Dataset'] == 'Train'],
    x='UMAP1', y='UMAP2',
    color='teal',
    label='Train',
    alpha=0.8
)

# Plot test points (more transparent)
sns.scatterplot(
    data=plot_df[plot_df['Dataset'] == 'OOD Test'],
    x='UMAP1', y='UMAP2',
    color='crimson',
    label='OOD Test',
    alpha=0.7
)
plt.title("UMAP of Train vs. TMQM Data")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.legend(title="Dataset")
plt.tight_layout()
plt.savefig("500_tmqm_500_qm9_train.png", dpi=300)
plt.show()
