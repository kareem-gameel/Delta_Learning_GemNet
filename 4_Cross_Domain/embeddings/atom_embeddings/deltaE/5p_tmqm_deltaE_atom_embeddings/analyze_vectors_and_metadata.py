import pandas as pd
import numpy as np

# === Load files ===
vectors_path = "carbon_nitrogen_vectors.tsv"
metadata_path = "carbon_nitrogen_metadata.tsv"

# === Load vectors file ===
vectors = np.loadtxt(vectors_path, delimiter="\t")

print("=== Vectors File ===")
print(f"Shape: {vectors.shape}")
if vectors.shape[1] != 512:
    print("⚠️ Each vector should have 512 dimensions! Double check your export.")
else:
    print("✅ Vector dimensions look correct.")

# === Load metadata file ===
metadata = pd.read_csv(metadata_path, sep="\t")

print("\n=== Metadata File ===")
print(f"Shape: {metadata.shape}")
print(f"Columns: {metadata.columns.tolist()}")
print(metadata.head())

# === Match number of rows ===
if vectors.shape[0] != metadata.shape[0]:
    print(f"⚠️ Mismatch: {vectors.shape[0]} vectors vs {metadata.shape[0]} metadata rows.")
else:
    print("✅ Same number of rows in vectors and metadata.")

# === Check atomic_number column ===
if "atomic_number" not in metadata.columns:
    print("⚠️ Missing 'atomic_number' column in metadata!")
else:
    print("✅ 'atomic_number' column found.")
    print("Unique atomic numbers:", metadata["atomic_number"].unique())