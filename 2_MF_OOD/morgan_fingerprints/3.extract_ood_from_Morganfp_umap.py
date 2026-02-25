import pandas as pd
import numpy as np
import umap

# Path to the Parquet file containing fingerprints
parquet_file = "tmqm_morgan_fp_neutral.parquet"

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

# Create a DataFrame for UMAP projections
umap_df = pd.DataFrame({"UMAP_1": embedding[:, 0], "UMAP_2": embedding[:, 1], "mol_id": mol_ids})

# Define the threshold for the isolated island based on UMAP_1 and UMAP_2
umap_island_df = umap_df[(umap_df["UMAP_1"] >= -5) & (umap_df["UMAP_1"] <= 0) &
                         (umap_df["UMAP_2"] >= 0) & (umap_df["UMAP_2"] <= 5)]

# Extract the corresponding molecules from the original dataframe
isolated_molecules = df[df["mol_id"].isin(umap_island_df["mol_id"])]

# Display the isolated molecules
print("✅ Isolated molecules:")
print(isolated_molecules)

# Optionally, you can save to a new file
isolated_molecules.to_csv("ood_mols.csv", index=False)