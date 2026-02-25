import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd
import matplotlib.patches as mpatches

def get_umap_model(matrix: np.ndarray, random_seed: int):
    """Fit UMAP model on training data"""
    reducer = umap.UMAP(
        random_state=random_seed,
        metric='euclidean'
    )
    return reducer.fit(matrix)

# Load training set
train_df_raw = pd.read_parquet("500_qm9_train_atomic_emb.parquet")

# Filter only Carbon (6) and Nitrogen (7)
mask = train_df_raw["atomic_numbers"].isin([6, 7])
train_df_raw = train_df_raw[mask]

train_embeddings = np.vstack(train_df_raw["atom_embedding"])
train_atomic_numbers = train_df_raw["atomic_numbers"].values

# Fit UMAP
umap_model = get_umap_model(train_embeddings, random_seed=42)
train_coord = umap_model.transform(train_embeddings)

# Plot DataFrame
train_df = pd.DataFrame({
    'UMAP1': train_coord[:, 0],
    'UMAP2': train_coord[:, 1],
    'Z': train_atomic_numbers
})

# Plot
plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=train_df,
    x='UMAP1',
    y='UMAP2',
    hue='Z',
    palette={6: "black", 7: "blue"},
    alpha=0.8,
    s=40,
    edgecolor='black',
    linewidth=0.4,
    legend=False  # disable default legend
)

# Custom legend
legend_handles = [
    mpatches.Patch(color='black', label='Carbon (6)'),
    mpatches.Patch(color='blue', label='Nitrogen (7)')
]
plt.legend(handles=legend_handles, title='Atomic Number')

plt.title("UMAP of Carbon and Nitrogen Atoms in QM9", fontsize=16)
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.tight_layout()
plt.savefig("umap_script_og.png", dpi=300)
plt.show()