import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd
from scipy.stats import gaussian_kde

# --- Load embeddings ---
train_embeddings = np.vstack(pd.read_parquet("500_qm9_train_embeddings.parquet")["gemnet_emb"])
test_embeddings = np.vstack(pd.read_parquet("500_tmqm_500_qm9_predicted_embeddings.parquet")["gemnet_emb"])

# --- Fit UMAP on train only ---
reducer = umap.UMAP(random_state=42, metric='euclidean')
train_coord = reducer.fit_transform(train_embeddings)
test_coord = reducer.transform(test_embeddings)

# --- Density for train points ---
train_density = gaussian_kde(train_coord.T)(train_coord.T)

# --- Create DataFrames ---
train_df = pd.DataFrame({'UMAP1': train_coord[:, 0], 'UMAP2': train_coord[:, 1], 'Density': train_density})
test_df = pd.DataFrame({'UMAP1': test_coord[:, 0], 'UMAP2': test_coord[:, 1], 'Dataset': 'OOD Test'})
train_df_overlay = pd.DataFrame({'UMAP1': train_coord[:, 0], 'UMAP2': train_coord[:, 1], 'Dataset': 'Train'})

# --- Combine for overlay plot ---
overlay_df = pd.concat([train_df_overlay, test_df], ignore_index=True)

# --- Plotting ---
fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True)

# === Left: Train UMAP with Density ===
sns.scatterplot(
    data=train_df,
    x='UMAP1', y='UMAP2', hue='Density',
    palette='viridis', ax=axes[0],
    s=40, alpha=0.8, edgecolor='w', linewidth=0.3
)
axes[0].set_title("QM9 500 Molecules Training Embedding (euclidean)", fontsize=16, pad=20)
axes[0].set_xlabel("UMAP Dimension 1", fontsize=14)
axes[0].set_ylabel("UMAP Dimension 2", fontsize=14)
axes[0].grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
axes[0].legend_.remove()

# Colorbar
norm = plt.Normalize(train_density.min(), train_density.max())
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes[0], orientation="vertical", fraction=0.045, pad=0.02)
cbar.set_label('Local Density', rotation=270, labelpad=20, fontsize=12)

# === Right: Train + OOD Overlay ===
sns.scatterplot(
    data=overlay_df[overlay_df['Dataset'] == 'Train'],
    x='UMAP1', y='UMAP2', color='teal', label='Train',
    alpha=0.8, s=40, ax=axes[1], edgecolor='w', linewidth=0.3
)
sns.scatterplot(
    data=overlay_df[overlay_df['Dataset'] == 'OOD Test'],
    x='UMAP1', y='UMAP2', color='crimson', label='OOD Test',
    alpha=0.3, s=40, ax=axes[1], edgecolor='w', linewidth=0.3
)
axes[1].set_title("TMQM Transformed on QM9 UMAP", fontsize=16, pad=20)
axes[1].set_xlabel("UMAP Dimension 1", fontsize=14)
axes[1].set_ylabel("")  # No label on second subplot for cleaner look
axes[1].grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
axes[1].legend(title="Dataset")

# --- Final styling ---
sns.despine(left=False, bottom=False)
plt.tight_layout()
plt.savefig("500_qm9_train_vs_tmqm_ood_umap_sidebyside.png", dpi=300, bbox_inches='tight')
plt.show()
