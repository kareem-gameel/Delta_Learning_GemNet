import numpy as np
import pandas as pd
import os
from sklearn.neighbors import NearestNeighbors
# from scipy.stats import pearsonr # Not needed for detection
# import matplotlib.pyplot as plt # Not needed for detection

# --- Configuration ---
# Paths to reference data (calculated once based on training/QM9)
BASE_DIR = os.path.dirname(os.path.dirname(__file__)) # Adjust if needed
QM9_EMB_PATH = os.path.join(BASE_DIR, "500_qm9_train_embeddings.parquet") # Assumes this has gemnet_emb_complete
QM9_EUC_DIST_PATH = os.path.join(BASE_DIR, "qm9_euclidean_distances_com.csv")
QM9_COS_DIST_PATH = os.path.join(BASE_DIR, "qm9_cosine_distances_com.csv")
EMBEDDING_COLUMN_NAME = "gemnet_emb_complete" # Crucial: Use the complete embeddings

# --- PHASE 1: Setup OOD Detector (Run Once or Load Pre-computed) ---

print("--- Setting up OOD Detector ---")

# Load QM9 reference embeddings
try:
    print(f"Loading QM9 reference embeddings from: {QM9_EMB_PATH}")
    qm9_df_ref = pd.read_parquet(QM9_EMB_PATH)
    # Ensure the correct embedding column exists
    if EMBEDDING_COLUMN_NAME not in qm9_df_ref.columns:
         raise ValueError(f"Column '{EMBEDDING_COLUMN_NAME}' not found in {QM9_EMB_PATH}. Please use the file with complete embeddings.")
    qm9_embeddings_ref = np.vstack(qm9_df_ref[EMBEDDING_COLUMN_NAME])
    print(f"Loaded {len(qm9_embeddings_ref)} QM9 reference embeddings.")
except Exception as e:
    print(f"Error loading QM9 reference embeddings: {e}")
    exit()

# Load pre-calculated intra-QM9 distances to determine thresholds
try:
    print(f"Loading intra-QM9 distances for threshold calculation...")
    qm9_euc_dist = pd.read_csv(QM9_EUC_DIST_PATH)
    qm9_cos_dist = pd.read_csv(QM9_COS_DIST_PATH)
    # Assuming the relevant column is named consistently, e.g., "LatentSpace_OOD_Distance"
    # Adjust column name if necessary based on how these files were created
    dist_col_name = "LatentSpace_OOD_Distance"
    if dist_col_name not in qm9_euc_dist.columns or dist_col_name not in qm9_cos_dist.columns:
        raise ValueError(f"Distance column '{dist_col_name}' not found in QM9 distance files.")

    # Calculate 99th percentile thresholds
    euc_thr = np.percentile(qm9_euc_dist[dist_col_name], 99)
    cos_thr = np.percentile(qm9_cos_dist[dist_col_name], 99)
    print(f"📊 Using thresholds: euc_thr = {euc_thr:.4f}, cos_thr = {cos_thr:.4f}")

except Exception as e:
    print(f"Error loading QM9 distances or calculating thresholds: {e}")
    # Optionally, hardcode thresholds if pre-calculated, e.g.:
    # euc_thr = 350.0 # Example value, replace with your actual threshold
    # cos_thr = 0.1   # Example value, replace with your actual threshold
    # print(f"⚠️ Warning: Using hardcoded thresholds: euc_thr={euc_thr}, cos_thr={cos_thr}")
    exit() # Exit if thresholds cannot be determined


# Fit NearestNeighbors models on the QM9 reference embeddings
print("Fitting NearestNeighbors models on QM9 data...")
nn_euc = NearestNeighbors(n_neighbors=1, metric='euclidean', n_jobs=-1) # Use n_jobs for potential speedup
nn_euc.fit(qm9_embeddings_ref)

nn_cos = NearestNeighbors(n_neighbors=1, metric='cosine', n_jobs=-1) # Cosine distance = 1 - cosine similarity
nn_cos.fit(qm9_embeddings_ref)
print("✅ OOD Detector Setup Complete.")


# --- PHASE 2: OOD Detection Function ---

def detect_ood(new_data_path: str):
    """
    Loads new molecule data, calculates distances to QM9 reference,
    and classifies molecules as In-Distribution or Out-of-Distribution.

    Args:
        new_data_path (str): Path to the parquet file containing embeddings
                             for new molecules (must have 'id' and
                             EMBEDDING_COLUMN_NAME columns).

    Returns:
        pandas.DataFrame: DataFrame with molecule IDs and their OOD status.
    """
    print(f"\n--- Running OOD Detection on: {new_data_path} ---")
    try:
        df_new = pd.read_parquet(new_data_path)
        if EMBEDDING_COLUMN_NAME not in df_new.columns or "id" not in df_new.columns:
             raise ValueError(f"Input file must contain 'id' and '{EMBEDDING_COLUMN_NAME}' columns.")
        new_embeddings = np.vstack(df_new[EMBEDDING_COLUMN_NAME])
        print(f"Loaded {len(new_embeddings)} new embeddings to classify.")
    except Exception as e:
        print(f"Error loading new data: {e}")
        return None

    # Calculate distances for new data relative to the QM9 reference set
    print("Calculating distances for new molecules...")
    distances_euc, _ = nn_euc.kneighbors(new_embeddings)
    distances_cos, _ = nn_cos.kneighbors(new_embeddings) # This gives cosine distance directly

    # Flatten distances (since k=1)
    distances_euc = distances_euc.flatten()
    distances_cos = distances_cos.flatten()

    # Classify each new molecule
    print("Classifying molecules...")
    ood_status = []
    for euc_dist, cos_dist in zip(distances_euc, distances_cos):
        # Classify as OOD if EITHER distance exceeds its threshold
        if euc_dist > euc_thr or cos_dist > cos_thr:
            ood_status.append("Out-of-Distribution")
        else:
            ood_status.append("In-Distribution")

    # Create results DataFrame
    df_results = pd.DataFrame({
        "mol_id": df_new["id"],
        "Euclidean_NN_Distance": distances_euc,
        "Cosine_NN_Distance": distances_cos,
        "OOD_Status": ood_status
    })

    print("✅ OOD Detection Complete.")
    return df_results

# --- PHASE 3: Example Usage ---
if __name__ == "__main__":
    # Replace with the actual path to your NEW unseen data embeddings file
    # This file should have been generated using the same GemNet model and
    # contain the 'id' and 'gemnet_emb_complete' columns.
    path_to_new_data = "../500_tmqm_500_qm9_predicted_embeddings.parquet" # <--- CHANGE THIS

    if os.path.exists(path_to_new_data):
        ood_results_df = detect_ood(path_to_new_data)
        if ood_results_df is not None:
            print("\n--- OOD Detection Results (Sample) ---")
            print(ood_results_df.head())
            print("\n--- OOD Status Counts ---")
            print(ood_results_df["OOD_Status"].value_counts())

            # Optionally save results
            # output_results_path = "new_data_ood_classification.csv"
            # ood_results_df.to_csv(output_results_path, index=False)
            # print(f"Full results saved to {output_results_path}")
    else:
        print(f"\n⚠️ Example Usage Skipped: Input file not found at '{path_to_new_data}'")
        print("⚠️ Please update 'path_to_new_data' variable to run detection.")