import numpy as np
import pandas as pd
import os
from sklearn.neighbors import NearestNeighbors

# === CONFIGURATION ===

TRAIN_EMB_PATH = os.path.join("totE_train_emb.parquet")
TRAIN_EUC_DIST_PATH = os.path.join("train_euclidean_distances_com.csv")
EMBEDDING_COLUMN_NAME = "gemnet_emb_complete"

# === PHASE 1: SETUP OOD DETECTOR ===
print("--- Setting up Euclidean-only OOD Detector ---")

print(f"Loading Train reference embeddings from: {TRAIN_EMB_PATH}")
train_df_ref = pd.read_parquet(TRAIN_EMB_PATH)
if EMBEDDING_COLUMN_NAME not in train_df_ref.columns:
    raise ValueError(f"'{EMBEDDING_COLUMN_NAME}' column not found in TRAIN embeddings.")

train_embeddings_ref = np.vstack(train_df_ref[EMBEDDING_COLUMN_NAME])
print(f"Loaded {len(train_embeddings_ref)} TRAIN reference embeddings.")

# Load Euclidean threshold
train_euc_dist = pd.read_csv(TRAIN_EUC_DIST_PATH)
dist_col = "LatentSpace_OOD_Distance"
euc_thr = np.percentile(train_euc_dist[dist_col], 95)
print(f"📊 Euclidean threshold (99th percentile): {euc_thr:.4f}")
print(f"🚦 Detection Mode: Euclidean-only")

# Fit NearestNeighbors model (euclidean only)
nn_euc = NearestNeighbors(n_neighbors=1, metric='euclidean', n_jobs=-1)
nn_euc.fit(train_embeddings_ref)

print("✅ OOD Detector Setup Complete.")

# === PHASE 2: DETECTION FUNCTION ===
def detect_ood(new_data_path: str):
    print(f"\n--- Detecting OOD from: {new_data_path} ---")
    df_new = pd.read_parquet(new_data_path)
    if "id" not in df_new.columns or EMBEDDING_COLUMN_NAME not in df_new.columns:
        raise ValueError("Input file must contain 'id' and correct embedding column.")

    new_embeddings = np.vstack(df_new[EMBEDDING_COLUMN_NAME])
    print(f"Loaded {len(new_embeddings)} embeddings.")

    distances_euc, _ = nn_euc.kneighbors(new_embeddings)
    distances_euc = distances_euc.flatten()

    ood_status = ["OOD" if euc > euc_thr else "In" for euc in distances_euc]

    return pd.DataFrame({
        "mol_id": df_new["id"],
        "Euclidean_NN_Distance": distances_euc,
        "OOD_Status": ood_status
    })

# === PHASE 3: RUN EXAMPLE ===
if __name__ == "__main__":
    path_to_new_data = os.path.join("totE_cctba_emb.parquet")
    if os.path.exists(path_to_new_data):
        results = detect_ood(path_to_new_data)
        print("\n--- OOD Status Counts ---")
        print(results["OOD_Status"].value_counts())
        print("\nSample:")
        print(results.head())
    else:
        print(f"❌ File not found: {path_to_new_data}")