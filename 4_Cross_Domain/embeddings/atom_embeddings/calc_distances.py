import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

# === Paths ===
paths = {
    "deltaE": {
        "train": "deltaE/5p_tmqm_deltaE_atom_embeddings/gemnet_all.parquet",
        "test":  "deltaE/5p_qm9_deltaE_atom_embeddings/gemnet_all.parquet"
    },
    "totE": {
        "train": "totE/5p_tmqm_totE_atom_embeddings/gemnet_all.parquet",
        "test":  "totE/5p_qm9_totE_atom_embeddings/gemnet_all.parquet"
    }
}

# === Element info ===
elements = ["C", "N", "O", "F"]
element_to_Z = {"C": 6, "N": 7, "O": 8, "F": 9}
results = {}

def get_scaled_embeddings(df):
    df["embedding"] = df["atom_embedding"].apply(np.array)
    return df

def compute_elementwise_distance(train_df, test_df, metric="euclidean"):
    distances = {}
    for elem in elements:
        Z = element_to_Z[elem]
        t_df = train_df[train_df["atomic_number"] == Z]
        s_df = test_df[test_df["atomic_number"] == Z]

        if t_df.empty or s_df.empty:
            distances[elem] = np.nan
            continue

        t_emb = np.stack(t_df["embedding"].values)
        s_emb = np.stack(s_df["embedding"].values)

        scaler = StandardScaler()
        t_scaled = scaler.fit_transform(t_emb)
        s_scaled = scaler.transform(s_emb)

        dist_matrix = pairwise_distances(t_scaled, s_scaled, metric=metric)
        mean_dist = np.mean(dist_matrix)
        distances[elem] = mean_dist
    return distances

# === Main Loop ===
for model in ["deltaE", "totE"]:
    print(f"\n🔍 Model: {model}")
    train_df = get_scaled_embeddings(pd.read_parquet(paths[model]["train"]))
    test_df = get_scaled_embeddings(pd.read_parquet(paths[model]["test"]))

    result = compute_elementwise_distance(train_df, test_df)
    for k, v in result.items():
        print(f"{k}: {v:.4f}")
    results[model] = result

# === Final Comparison Summary ===
print("\n📊 Mean Inter-Set Distance (Train–Test per Element):")
for elem in elements:
    de = results["deltaE"].get(elem, np.nan)
    te = results["totE"].get(elem, np.nan)
    print(f"{elem}:  ΔE = {de:.4f}   |   totE = {te:.4f}")