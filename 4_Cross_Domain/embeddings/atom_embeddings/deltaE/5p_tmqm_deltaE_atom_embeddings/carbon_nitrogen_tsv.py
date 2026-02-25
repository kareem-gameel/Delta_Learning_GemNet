import pandas as pd
import numpy as np

# === Load full parquet file ===
df = pd.read_parquet("gemnet_all.parquet")

# === Filter for Carbon (6) and Nitrogen (7) atoms ===
df_subset = df[df["atomic_number"].isin([6, 7])].reset_index(drop=True)

# === Safety checks ===
assert df_subset.shape[0] > 0, "No C or N atoms found!"
assert df_subset["atom_embedding"].apply(len).nunique() == 1, "Inconsistent embedding lengths!"

# === Save vector embeddings ===
vectors = np.vstack(df_subset["atom_embedding"].values)
np.savetxt("carbon_nitrogen_vectors.tsv", vectors, delimiter="\t", fmt="%.8f")

# === Save metadata with atomic_number ===
meta = pd.DataFrame({
    "ID": range(len(df_subset)),
    "atomic_number": df_subset["atomic_number"].astype(int)
})
meta.to_csv("carbon_nitrogen_metadata.tsv", sep="\t", index=False)

print(f"✅ Saved carbon_nitrogen_vectors.tsv ({vectors.shape}) and carbon_nitrogen_metadata.tsv ({meta.shape})")
