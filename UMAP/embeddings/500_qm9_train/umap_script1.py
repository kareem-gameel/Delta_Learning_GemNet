import matplotlib.pyplot as plt
import numpy as np
import umap
import seaborn as sns
import pandas as pd
import matplotlib.patches as mpatches

# === Paths ===
paths = {
    "qm9": {
        "train": "500_qm9_train_atomic_emb.parquet"
    }
}

# === Config ===
target_atomic_numbers = [6, 7]  # Elements to visualize (Carbon, Nitrogen)
model_type = "qm9"  # "deltaE" or "totE"

# === Load and filter by element(s) ===
df = pd.read_parquet(paths[model_type]["train"])
df = df[df["atomic_numbers"].isin(target_atomic_numbers)]
df["embedding"] = df["atom_embedding"]

embeddings = np.vstack(df["embedding"])
element_labels = df["atomic_numbers"].map({6: "C", 7: "N"})

# === UMAP (using Script 1 logic) ===
def get_umap_model(matrix: np.ndarray, random_seed: int):
    reducer = umap.UMAP(random_state=random_seed, metric='euclidean')
    return reducer.fit(matrix)

umap_model = get_umap_model(embeddings, random_seed=42)
umap_proj = umap_model.transform(embeddings)

# === Prepare plot data ===
plot_df = pd.DataFrame(umap_proj, columns=["UMAP1", "UMAP2"])
plot_df["Element"] = element_labels
plot_df["Atomic Index"] = df["atom_index"].values
plot_df["Mol Index"] = df["mol_index"].values

# === Plot ===
plt.figure(figsize=(10, 7))
sns.scatterplot(data=plot_df, x="UMAP1", y="UMAP2", hue="Element", s=12, alpha=1, palette={"C": "black", "N": "blue"})
plt.title("UMAP of Carbon and Nitrogen Atoms in QM9 (Script 1)", fontsize=16)
plt.legend(title="Element")
plt.tight_layout()
plt.savefig("umap_script1.png", dpi=300)
plt.show()