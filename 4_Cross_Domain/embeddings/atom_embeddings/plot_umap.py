import pandas as pd
import numpy as np
import umap
import matplotlib.pyplot as plt
import seaborn as sns

# === Paths ===
paths = {
    "deltaE": {
        "train": "deltaE/5p_tmqm_deltaE_atom_embeddings/gemnet_all.parquet",
        "test":  "deltaE/5p_qm9_deltaE_atom_embeddings/gemnet_all.parquet"
    },
    "totE": {
        "train": "totE/5p_tmqm_totE_atom_embeddings/gemnet_all.parquet",
        "test":  "totE/5p_qm9_totE_atom_embeddings/gemnet_all.parquet"
    }
}

# Element to plot
target_atomic_number = 6  # Carbon

# Model to plot: "deltaE" or "totE"
model_type = "totE"

# === Load Data ===
def load_and_filter(path, atomic_number):
    df = pd.read_parquet(path)
    df["embedding"] = df["atom_embedding"].apply(np.array)
    return np.stack(df[df["atomic_number"] == atomic_number]["embedding"].values)

train_embeddings = load_and_filter(paths[model_type]["train"], target_atomic_number)
test_embeddings  = load_and_filter(paths[model_type]["test"], target_atomic_number)

# === Fit UMAP ===
umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42)
umap_model.fit(train_embeddings)

train_umap = umap_model.transform(train_embeddings)
test_umap  = umap_model.transform(test_embeddings)

# === Combine for plotting ===
train_df = pd.DataFrame(train_umap, columns=["UMAP1", "UMAP2"])
train_df["Dataset"] = "Train"
test_df = pd.DataFrame(test_umap, columns=["UMAP1", "UMAP2"])
test_df["Dataset"] = "Test"
plot_df = pd.concat([train_df, test_df], ignore_index=True)

# === Plot ===
plt.figure(figsize=(10, 7))
sns.scatterplot(data=plot_df, x="UMAP1", y="UMAP2", hue="Dataset", alpha=0.7, palette={"Train": "teal", "Test": "crimson"})
plt.title(f"UMAP of Atomic Embeddings for Element {target_atomic_number} ({model_type})")
plt.tight_layout()
plt.savefig(f"umap_{model_type}_element_{target_atomic_number}.png", dpi=300)
plt.show()