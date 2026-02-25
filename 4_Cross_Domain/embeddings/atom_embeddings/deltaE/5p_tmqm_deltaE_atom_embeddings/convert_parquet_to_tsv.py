import pandas as pd
import numpy as np

# Load parquet
df = pd.read_parquet("gemnet_all.parquet")

# VECTORS FILE
embeddings = np.stack(df["atom_embedding"].values)
np.savetxt("tmqm_deltaE_vectors.tsv", embeddings, delimiter="\t")  # <-- UMAP input file

# METADATA FILE (optional)
df[["mol_index", "atom_index", "atomic_number"]].to_csv("tmqm_deltaE_metadata.tsv", sep="\t", index=False)