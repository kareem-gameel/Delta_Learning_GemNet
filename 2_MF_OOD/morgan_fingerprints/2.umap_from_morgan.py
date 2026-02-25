import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import umap
import seaborn as sns

# Path to the Parquet file containing fingerprints
parquet_file = "tmqm_morganFP_neutral.parquet"

# Load the fingerprints
print("📂 Loading fingerprints...")
df = pd.read_parquet(parquet_file)

# Convert fingerprints to NumPy array
fingerprints = np.vstack(df["morgan_fp"].values)  # Shape (N, 2048)
mol_ids = df["mol_id"].values  # Store molecule IDs

print(f"✅ Loaded {len(fingerprints)} fingerprints.")

# Apply UMAP for dimensionality reduction
print("🔍 Applying UMAP...")
umap_reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="jaccard", random_state=42)
embedding = umap_reducer.fit_transform(fingerprints)

# Create a DataFrame for plotting
umap_df = pd.DataFrame({"UMAP_1": embedding[:, 0], "UMAP_2": embedding[:, 1], "mol_id": mol_ids})

# 🎨 Professional Scientific Plot
plt.figure(figsize=(8, 6), dpi=300)
sns.scatterplot(x="UMAP_1", y="UMAP_2", data=umap_df, s=5, alpha=0.7, color="royalblue", edgecolor=None)

# Plot Aesthetics
plt.xlabel("UMAP Dimension 1", fontsize=14, fontweight="bold")
plt.ylabel("UMAP Dimension 2", fontsize=14, fontweight="bold")
plt.title("UMAP Projection of Neutral tmQM Molecules", fontsize=16, fontweight="bold")
plt.grid(True, linestyle="--", alpha=0.5)

# Save Figure
plt.savefig("umap_morganFP_neutral.png", dpi=300, bbox_inches="tight")
plt.show()

print("✅ UMAP plot saved as 'umap_morganFP_neutral.png'.")