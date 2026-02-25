import numpy as np
import pandas as pd
import os
from sklearn.neighbors import KernelDensity

# === CONFIGURATION ===
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

QM9_EMB_PATH = os.path.join(BASE_DIR, "500_qm9_train_embeddings.parquet")
EMBEDDING_COLUMN_NAME = "gemnet_emb"

# === PHASE 1: SETUP OOD DETECTOR (KDE) ===
print("--- Setting up KDE-based OOD Detector ---")

print(f"Loading QM9 reference embeddings from: {QM9_EMB_PATH}")
qm9_df_ref = pd.read_parquet(QM9_EMB_PATH)
if EMBEDDING_COLUMN_NAME not in qm9_df_ref.columns:
    raise ValueError(f"'{EMBEDDING_COLUMN_NAME}' column not found in QM9 embeddings.")

qm9_embeddings_ref = np.vstack(qm9_df_ref[EMBEDDING_COLUMN_NAME])
print(f"Loaded {len(qm9_embeddings_ref)} QM9 reference embeddings.")

# Fit KDE model on QM9 embeddings
kde_model = KernelDensity(kernel="gaussian", bandwidth=1.0)
kde_model.fit(qm9_embeddings_ref)

# Evaluate density on training set to compute threshold
qm9_log_dens = kde_model.score_samples(qm9_embeddings_ref)
qm9_kde_scores = -qm9_log_dens  # Higher = more OOD

kde_thr = np.percentile(qm9_kde_scores, 99)
print(f"📊 KDE threshold (99th percentile of -log density): {kde_thr:.2f}")
print(f"🚦 Detection Mode: KDE (log density)")

print("✅ OOD Detector Setup Complete.")

# === PHASE 2: DETECTION FUNCTION ===
def detect_ood(new_data_path: str):
    print(f"\n--- Detecting OOD from: {new_data_path} ---")
    df_new = pd.read_parquet(new_data_path)
    if "id" not in df_new.columns or EMBEDDING_COLUMN_NAME not in df_new.columns:
        raise ValueError("Input file must contain 'id' and correct embedding column.")

    new_embeddings = np.vstack(df_new[EMBEDDING_COLUMN_NAME])
    print(f"Loaded {len(new_embeddings)} embeddings.")

    log_density_scores = kde_model.score_samples(new_embeddings)
    kde_scores = -log_density_scores  # Higher = lower density = more OOD

    ood_status = ["OOD" if score > kde_thr else "In" for score in kde_scores]

    return pd.DataFrame({
        "mol_id": df_new["id"],
        "KDE_OOD_Score": kde_scores,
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