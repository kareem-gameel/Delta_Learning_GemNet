import pandas as pd

# File paths
deltaE_path = "deltaE_embeddings/deltaE_id_train_embeddings.parquet"
totE_path = "totE_embeddings/totE_id_train_embeddings.parquet"

# Load files
deltaE_df = pd.read_parquet(deltaE_path)
totE_df = pd.read_parquet(totE_path)

# Print summary info
print("=== deltaE_embeddings.parquet ===")
print(deltaE_df.info())
print("\nFirst few rows:")
print(deltaE_df.head())

print("\n=== totE_embeddings.parquet ===")
print(totE_df.info())
print("\nFirst few rows:")
print(totE_df.head())
