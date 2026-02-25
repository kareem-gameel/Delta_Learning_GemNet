import numpy as np
import pandas as pd
import os
from sklearn.neighbors import NearestNeighbors

# === CONFIGURATION ===
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

QM9_EMB_PATH = os.path.join(BASE_DIR, "500_qm9_train_embeddings.parquet")
QM9_COS_DIST_PATH = os.path.join(BASE_DIR, "qm9_cosine_distances_com.csv")
EMBEDDING_COLUMN_NAME = "gemnet_emb_complete"

# === PHASE 1: SETUP OOD DETECTOR ===
print("--- Setting up Cosine-only OOD Detector ---")

print(f"Loading QM9 reference embeddings from: {QM9_EMB_PATH}")
qm9_df_ref = pd.read_parquet(QM9_EMB_PATH)
if EMBEDDING_COLUMN_NAME not in qm9_df_ref.columns:
    raise ValueError(f"'{EMBEDDING_COLUMN_NAME}' column not found in QM9 embeddings.")

qm9_embeddings_ref = np.vstack(qm9_df_ref[EMBEDDING_COLUMN_NAME])
print(f"Loaded {len(qm9_embeddings_ref)} QM9 reference embeddings.")

# Load cosine threshold
qm9_cos_dist = pd.read_csv(QM9_COS_DIST_PATH)
dist_col = "LatentSpace_OOD_Distance"
cos_thr = np.percentile(qm9_cos_dist[dist_col], 99)
print(f"📊 Cosine threshold (99th percentile): {cos_thr:.4f}")
print(f"🚦 Detection Mode: Cosine-only")

# Fit NearestNeighbors model (cosine only)
nn_cos = NearestNeighbors(n_neighbors=1, metric='cosine', n_jobs=-1)
nn_cos.fit(qm9_embeddings_ref)

print("✅ OOD Detector Setup Complete.")

# === PHASE 2: DETECTION FUNCTION ===
def detect_ood(new_data_path: str):
    print(f"\n--- Detecting OOD from: {new_data_path} ---")
    df_new = pd.read_parquet(new_data_path)
    if "id" not in df_new.columns or EMBEDDING_COLUMN_NAME not in df_new.columns:
        raise ValueError("Input file must contain 'id' and correct embedding column.")

    new_embeddings = np.vstack(df_new[EMBEDDING_COLUMN_NAME])
    print(f"Loaded {len(new_embeddings)} embeddings.")

    distances_cos, _ = nn_cos.kneighbors(new_embeddings)
    distances_cos = distances_cos.flatten()

    ood_status = ["OOD" if cos > cos_thr else "In" for cos in distances_cos]

    return pd.DataFrame({
        "mol_id": df_new["id"],
        "Cosine_NN_Distance": distances_cos,
        "OOD_Status": ood_status
    })

# === PHASE 3: RUN EXAMPLE ===
if __name__ == "__main__":
    path_to_new_data = os.path.join(BASE_DIR, "500_tmqm_500_qm9_predicted_embeddings.parquet")
    if os.path.exists(path_to_new_data):
        results = detect_ood(path_to_new_data)
        print("\n--- OOD Status Counts ---")
        print(results["OOD_Status"].value_counts())
        print("\nSample:")
        print(results.head())
    else:
        print(f"❌ File not found: {path_to_new_data}")