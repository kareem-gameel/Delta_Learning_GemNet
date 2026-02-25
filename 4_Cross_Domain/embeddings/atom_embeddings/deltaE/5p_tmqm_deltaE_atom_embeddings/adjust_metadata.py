import pandas as pd

# Load the original metadata
metadata_path = "tmqm_deltaE_metadata.tsv"  # or whatever your path is
df = pd.read_csv(metadata_path, sep="\t")

# Prepare simplified file with atomic number as label
df_simple = pd.DataFrame({
    "ID": range(len(df)),
    "atomic_number": df["atomic_number"].astype(int)  # safer for color grouping
})

# Save
df_simple.to_csv("tmqm_deltaE_metadata_for_umap.tsv", sep="\t", index=False)
print("✅ metadata_for_umap.tsv saved. Ready for UMAP upload.")