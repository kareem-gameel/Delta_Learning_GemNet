import os
import pandas as pd
import numpy as np
import umap
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------- STEP 1: Merge All Parquet Files ----------------------
def merge_parquet_files(directory: str, output_file: str):
    """
    Reads all parquet files in a directory, merges them into a single DataFrame,
    and saves the merged DataFrame to a new parquet file.
    
    Args:
        directory (str): Path to the directory containing parquet files.
        output_file (str): Path to save the merged parquet file.
    
    Returns:
        pd.DataFrame: Merged DataFrame.
    """
    print("🔄 Merging all Parquet files...")

    # List all parquet files
    parquet_files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".parquet")]
    
    # Read and concatenate all files
    all_dfs = [pd.read_parquet(f) for f in parquet_files]
    embeddings_df = pd.concat(all_dfs, ignore_index=True)

    # Save merged DataFrame for future use
    embeddings_df.to_parquet(output_file)
    
    print(f"✅ Merged {len(parquet_files)} files into {output_file}")
    return embeddings_df

if __name__ == "__main__":
    embeddings_dir = "./"  # Change this if needed
    merged_file = os.path.join(embeddings_dir, "gemnet_all.parquet")

    # Step 1: Merge all Parquet files
    embeddings_df = merge_parquet_files(embeddings_dir, merged_file)
