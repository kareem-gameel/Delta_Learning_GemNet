import pandas as pd
import numpy as np

# === Load original full parquet file ===
df = pd.read_parquet("gemnet_all.parquet")

# === Filter only Carbon atoms (atomic_number == 6) ===
df_carbons = df[df["atomic_number"] == 6].reset_index(drop=True)

# === Sanity check ===
assert df_carbons.shape[0] > 0, "No carbon atoms found!"
assert df_carbons["atom_embedding"].apply(len).nunique() == 1, "Inconsistent embedding lengths"

# === Save carbon vectors ===
vectors = np.vstack(df_carbons["atom_embedding"].values)
np.savetxt("carbon_vectors.tsv", vectors, delimiter="\t", fmt="%.8f")

# === Save carbon metadata ===
meta = pd.DataFrame({
    "ID": range(len(df_carbons)),
    "atomic_number": [6] * len(df_carbons)
})
meta.to_csv("carbon_metadata.tsv", sep="\t", index=False)

print(f"✅ Saved carbon_vectors.tsv ({vectors.shape}) and carbon_metadata.tsv ({meta.shape})")