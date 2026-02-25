import matplotlib.pyplot as plt
import numpy as np
import umap
import pandas as pd
import matplotlib.colors as mcolors
import seaborn as sns

def get_umap_model(matrix: np.ndarray, random_seed: int):
    reducer = umap.UMAP(
        random_state=random_seed,
        metric='euclidean'
    )
    return reducer.fit(matrix)

# Load embeddings
train_df_raw = pd.read_parquet("500_qm9_train_atomic_emb.parquet")
train_embeddings = np.vstack(train_df_raw["atom_embedding"])
train_atomic_numbers = train_df_raw["atomic_numbers"].values

test_df_raw = pd.read_parquet("500_tmqm_500_qm9_predicted_atomic_emb.parquet")
test_embeddings = np.vstack(test_df_raw["atom_embedding"])
test_atomic_numbers = test_df_raw["atomic_numbers"].values

# 🧪 Concatenate train + test
all_embeddings = np.vstack([train_embeddings, test_embeddings])
all_atomic_numbers = np.concatenate([train_atomic_numbers, test_atomic_numbers])

# Fit and transform on combined data
umap_model = get_umap_model(all_embeddings, random_seed=42)
all_coord = umap_model.transform(all_embeddings)

# Build combined DataFrame
combined_df = pd.DataFrame({
    'UMAP1': all_coord[:, 0],
    'UMAP2': all_coord[:, 1],
    'Z': all_atomic_numbers
})

# Coloring logic
target_set = {1, 6, 7, 8, 9}
others = sorted(set(combined_df['Z']) - target_set)
palette = sns.color_palette("tab10", n_colors=len(others))
color_map = {z: palette[i] for i, z in enumerate(others)}

combined_df['color'] = combined_df['Z'].apply(lambda z: "lightpink" if z in target_set else color_map[z])
combined_df['alpha'] = combined_df['Z'].apply(lambda z: 0.2 if z in target_set else 0.9)
combined_df['marker'] = combined_df['Z'].apply(lambda z: 'o' if z in target_set else 'D')
combined_df['final_color'] = combined_df.apply(lambda row: mcolors.to_rgba(row['color'], row['alpha']), axis=1)

# Plot
plt.figure(figsize=(12, 8))
for marker in ['o', 'D']:
    sub_df = combined_df[combined_df['marker'] == marker]
    plt.scatter(
        sub_df['UMAP1'], sub_df['UMAP2'],
        c=sub_df['final_color'].tolist(),
        marker=marker,
        s=40,
        edgecolors='none'
    )

plt.title("Atomic Embeddings UMAP (fit+transform on QM9+TMQM)", fontsize=16)
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")

# Add a little cheeky annotation
plt.text(
    0.99, 0.01,
    "Z = 1,6,7,8,9 shown in pink circles (merged manifold: QM9+TMQM)",
    transform=plt.gca().transAxes,
    fontsize=10,
    ha='right',
    va='bottom',
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.5)
)

plt.tight_layout()
plt.savefig("atomic_umap_fit_on_both.png", dpi=300)
plt.show()