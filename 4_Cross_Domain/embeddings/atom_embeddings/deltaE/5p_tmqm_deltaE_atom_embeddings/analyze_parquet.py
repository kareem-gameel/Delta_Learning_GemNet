import pandas as pd
import numpy as np

# === Load parquet ===
file_path = "gemnet_all.parquet"
df = pd.read_parquet(file_path)

# === Basic info ===
print("=== Basic Info ===")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(df.dtypes)
print("\nNulls per column:\n", df.isnull().sum())

# === Check if atom embeddings are stored as arrays ===
embedding_column = None
for col in df.columns:
    if df[col].apply(lambda x: isinstance(x, (list, np.ndarray))).all():
        embedding_column = col
        break

if embedding_column:
    print(f"\nFound embedding column: {embedding_column}")
    print(f"Example embedding shape: {np.array(df[embedding_column].iloc[0]).shape}")
else:
    print("\nNo array-like embedding column detected.")

# === Unique identifiers ===
if "mol_index" in df.columns:
    print(f"\nUnique molecules: {df['mol_index'].nunique()}")
if "atom_index" in df.columns:
    print(f"Max atoms per molecule (approx): {df.groupby('mol_index')['atom_index'].max().max() + 1}")

# === Preview ===
print("\n=== Sample rows ===")
print(df.head())

# === Descriptive stats on embedding norms (optional) ===
if embedding_column:
    df["embedding_norm"] = df[embedding_column].apply(lambda x: np.linalg.norm(x))
    print("\n=== Embedding Norm Stats ===")
    print(df["embedding_norm"].describe())

# === Preview selected columns + truncated embeddings ===
print("\n=== First few rows with truncated embeddings ===")
trunc_dim = 10  # number of dimensions to show

preview_df = df.head().copy()
preview_df["embedding_trunc"] = preview_df["atom_embedding"].apply(lambda x: x[:trunc_dim])

pd.set_option("display.max_colwidth", None)
print("\n=== First few rows with truncated embeddings ===")
print(preview_df[["atom_index", "mol_index", "atomic_number", "embedding_trunc"]].to_string(index=False))
