import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd

# === Paths ===
paths = {
    "qm9": {
        "train": "500_qm9_train_atomic_emb.parquet"
    }
}

# === Config ===
target_atomic_numbers = [6, 7]  # Elements to visualize (Carbon, Nitrogen)
model_type = "qm9"

# === Load and filter by element(s) ===
df = pd.read_parquet(paths[model_type]["train"])
df = df[df["atomic_numbers"].isin(target_atomic_numbers)].reset_index(drop=True)

# === Prepare data ===
embeddings = np.vstack(df["atom_embedding"])
element_labels = df["atomic_numbers"].map({6: "C", 7: "N"})

# Optional: fingerprint embeddings for debugging
print("Embedding hash:", hash(embeddings.tobytes()))

# === UMAP ===
umap_model = umap.UMAP(metric="euclidean", n_neighbors=15, min_dist=0.1, random_state=42)
umap_proj = umap_model.fit_transform(embeddings)

# === Plot DataFrame ===
plot_df = pd.DataFrame(umap_proj, columns=["UMAP1", "UMAP2"])
plot_df["Element"] = element_labels
plot_df["Atomic Index"] = df["atom_index"].values
plot_df["Mol Index"] = df["mol_index"].values

# === Plot ===
plt.figure(figsize=(10, 7))
sns.scatterplot(data=plot_df, x="UMAP1", y="UMAP2", hue="Element", s=12, alpha=1, palette="Set2")
plt.title("UMAP of Carbon and Nitrogen Atoms in QM9", fontsize=16)
plt.legend(title="Element")
plt.tight_layout()
plt.savefig("umap_script_fixed.png", dpi=300)
plt.show()