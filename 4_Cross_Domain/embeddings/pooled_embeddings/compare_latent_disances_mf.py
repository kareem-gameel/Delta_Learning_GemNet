import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import StandardScaler
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === Parameters ===
metric = "euclidean"  # or "cosine"
k = 5
save_dir = "comparison_plots_mf"
os.makedirs(save_dir, exist_ok=True)
sns.set(style="whitegrid", font_scale=1.4)

# Output file for distance stats
results_txt = os.path.join(save_dir, "distance_comparison_results.txt")
with open(results_txt, "w") as f:
    f.write("Latent Distance Comparison Results\n")
    f.write("==================================\n\n")

# === Load deltaE embeddings ===
deltaE_train = np.vstack(pd.read_parquet("deltaE_embeddings/deltaE_mf_train_emb.parquet")["gemnet_emb_complete"])
deltaE_test = np.vstack(pd.read_parquet("deltaE_embeddings/deltaE_mf_trained_qm9_predictions.parquet_trained_qm9_predictions.parquet")["gemnet_emb_complete"])

# === Load totE embeddings ===
totE_train = np.vstack(pd.read_parquet("totE_embeddings/totE_mf_train_emb.parquet")["gemnet_emb_complete"])
totE_test = np.vstack(pd.read_parquet("totE_embeddings/totE_mf_trained_qm9_predictions.parquet")["gemnet_emb_complete"])

# === Normalize (z-score standardization) ===
scaler_d = StandardScaler()
deltaE_train_scaled = scaler_d.fit_transform(deltaE_train)
deltaE_test_scaled = scaler_d.transform(deltaE_test)

scaler_t = StandardScaler()
totE_train_scaled = scaler_t.fit_transform(totE_train)
totE_test_scaled = scaler_t.transform(totE_test)

# === Distance Functions ===
def compute_distances(train, test, metric, k):
    centroid = train.mean(axis=0)
    centroid_dist = np.linalg.norm(test - centroid, axis=1) if metric == "euclidean" else pairwise_distances(test, centroid.reshape(1, -1), metric=metric).flatten()
    all_dists = pairwise_distances(test, train, metric=metric)
    nn_dist = all_dists.min(axis=1)
    knn_dist = np.sort(all_dists, axis=1)[:, :k].mean(axis=1)
    return centroid_dist, nn_dist, knn_dist

# === Compute distances ===
deltaE_centroid, deltaE_nn, deltaE_knn = compute_distances(deltaE_train_scaled, deltaE_test_scaled, metric, k)
totE_centroid, totE_nn, totE_knn = compute_distances(totE_train_scaled, totE_test_scaled, metric, k)

# === Statistical Comparison and Plotting ===
def compare_distributions(a, b, label, filename):
    stat, p = mannwhitneyu(a, b, alternative='two-sided')
    result_string = (
        f"{label} Distance:\n"
        f"  ΔE   mean = {np.mean(a):.4f}, std = {np.std(a):.4f}\n"
        f"  totE mean = {np.mean(b):.4f}, std = {np.std(b):.4f}\n"
        f"  Mann-Whitney U = {stat:.2f}, p-value = {p:.4f}\n\n"
    )
    print(result_string)

    with open(results_txt, "a") as f:
        f.write(result_string)

    df = pd.DataFrame({
        "Distance": np.concatenate([a, b]),
        "Model": ["ΔE"] * len(a) + ["totE"] * len(b)
    })

    plt.figure(figsize=(7, 5))
    ax = sns.violinplot(x="Model", y="Distance", data=df, inner="box", palette="muted", cut=0)

    # Add dashed lines for means
    mean_deltaE = np.mean(a)
    mean_totE = np.mean(b)
    ax.axhline(mean_deltaE, color="#4C72B0", linestyle="--", linewidth=1, label=f"ΔE mean = {mean_deltaE:.2f}")
    ax.axhline(mean_totE, color="#DD8452", linestyle="--", linewidth=1, label=f"totE mean = {mean_totE:.2f}")

    # Add p-value in legend
    ax.legend(title=f"p = {p:.4f}", loc="upper right")

    plt.title(f"{label} Distance Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, filename), dpi=300)
    plt.close()

# === Run and Save ===
compare_distributions(deltaE_centroid, totE_centroid, "Centroid", "centroid_distance.png")
compare_distributions(deltaE_nn, totE_nn, "Nearest Neighbor", "nn_distance.png")
compare_distributions(deltaE_knn, totE_knn, f"{k}-Nearest Neighbors", f"{k}nn_distance.png")