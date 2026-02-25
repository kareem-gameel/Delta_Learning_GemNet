import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd

def get_umap_model(matrix: np.ndarray, random_seed: int):
    """Fit UMAP model on training data"""
    reducer = umap.UMAP(
        random_state=random_seed,
        metric='euclidean'
    )
    return reducer.fit(matrix)

# Load training set
train_df_raw = pd.read_parquet("500_qm9_train_atomic_emb.parquet")
train_embeddings = np.vstack(train_df_raw["atom_embedding"])
train_atomic_numbers = train_df_raw["atomic_numbers"].values

# Load OOD test set
test_df_raw = pd.read_parquet("500_tmqm_500_qm9_predicted_atomic_emb.parquet")
test_embeddings = np.vstack(test_df_raw["atom_embedding"])
test_atomic_numbers = test_df_raw["atomic_numbers"].values

# Fit UMAP only on training embeddings
umap_model = get_umap_model(train_embeddings, random_seed=42)

# Transform both sets
train_coord = umap_model.transform(train_embeddings)
test_coord = umap_model.transform(test_embeddings)

# Create separate DataFrames
qm9_df = pd.DataFrame({
    'UMAP1': train_coord[:, 0],
    'UMAP2': train_coord[:, 1],
    # 'Z': train_atomic_numbers,  # intentionally NOT included so Seaborn won't color by Z
})

tmqm_df = pd.DataFrame({
    'UMAP1': test_coord[:, 0],
    'UMAP2': test_coord[:, 1],
    'Z': test_atomic_numbers,  # included so we can hue by Z
})

plt.figure(figsize=(12, 8))

# Plot QM9 as gray, faded
sns.scatterplot(
    data=qm9_df,
    x='UMAP1',
    y='UMAP2',
    color='gray',
    alpha=0.3,
    s=40,
    edgecolor='none'
)

# Plot TMQM color-coded by atomic number
sc = sns.scatterplot(
    data=tmqm_df,
    x='UMAP1',
    y='UMAP2',
    hue='Z',
    palette='tab10',
    alpha=0.9,
    s=40,
    edgecolor='black',
    linewidth=0.4
)

# Hide legend if you want
sc.legend_.remove()

plt.title("Atomic Embeddings UMAP (TMQM vivid by Z, QM9 faded gray)", fontsize=16)
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.tight_layout()
plt.savefig("500_tmqm_500_qm9_train_colored_by_Z_faded_qm9.png", dpi=300)
plt.show()