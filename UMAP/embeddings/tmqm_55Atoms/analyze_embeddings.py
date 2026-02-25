import pandas as pd

# Load the parquet file
df = pd.read_parquet("tmqm55_test.parquet")  # or tmqm55_train.parquet

# Extract one vector to get dimensionality
example_vector = df["gemnet_emb_concatAtoms"].iloc[0]
concat_length = len(example_vector)

# Calculate per-atom dimension
D = concat_length // 55
print(f"🧠 Each embedding is of length {concat_length}, implying per-atom dim = {D}")

# Now validate all rows
invalid_rows = df[df["gemnet_emb_concatAtoms"].apply(lambda x: len(x) != 55 * D)]

if len(invalid_rows) == 0:
    print("✅ All concatenated atomic embeddings are of correct size.")
else:
    print(f"❌ Found {len(invalid_rows)} invalid embedding(s) with incorrect length.")
    print(invalid_rows[["mol_id", "gemnet_emb_concatAtoms"]].head())