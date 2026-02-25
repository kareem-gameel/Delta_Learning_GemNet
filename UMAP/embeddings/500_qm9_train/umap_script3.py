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
atomic_numbers = df["atomic_numbers"].values  # <- key difference

# === UMAP ===
umap_model = umap.UMAP(metric="euclidean", random_state=42)
umap_proj = umap_model.fit_transform(embeddings)

# === Prepare plot data ===
plot_df = pd.DataFrame(umap_proj, columns=["UMAP1", "UMAP2"])
plot_df["Z"] = atomic_numbers
plot_df["Atomic Index"] = df["atom_index"].values
plot_df["Mol Index"] = df["mol_index"].values

# === Plot ===
plt.figure(figsize=(10, 7))
sns.scatterplot(data=plot_df, x="UMAP1", y="UMAP2", hue="Z", s=12, alpha=1, palette={6: "black", 7: "blue"})
plt.title("UMAP of Carbon and Nitrogen Atoms in QM9 (Script 1)", fontsize=16)
legend_handles = [
    mpatches.Patch(color='black', label='Carbon (6)'),
    mpatches.Patch(color='blue', label='Nitrogen (7)')
]
plt.legend(handles=legend_handles, title="Atomic Number")
plt.tight_layout()
plt.savefig("umap_script3.png", dpi=300)
plt.show()