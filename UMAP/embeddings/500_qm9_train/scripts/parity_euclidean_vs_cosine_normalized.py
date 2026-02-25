import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import MinMaxScaler

# Set working paths
base_dir = os.path.dirname(os.path.dirname(__file__))
euclidean_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances.csv")
cosine_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances.csv")
output_path = os.path.join(base_dir, "png_files", "parity_plot_normalized_distances.png")

# Load both distance files
df_euc = pd.read_csv(euclidean_path)
df_cos = pd.read_csv(cosine_path)

# Merge on mol_id (will create duplicate column names)
df_merged = pd.merge(df_euc, df_cos, on="mol_id", suffixes=("_euclidean", "_cosine"))

# Normalize both columns to [0, 1]
scaler = MinMaxScaler()
df_merged[["Euclidean_Distance", "Cosine_Distance"]] = scaler.fit_transform(
    df_merged[["LatentSpace_OOD_Distance_euclidean", "LatentSpace_OOD_Distance_cosine"]]
)

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(
    df_merged["Euclidean_Distance"],
    df_merged["Cosine_Distance"],
    alpha=0.7,
    s=20,
    edgecolors='k'
)

# Add y = x line
plt.plot([0, 1], [0, 1], '--', color='gray', linewidth=1, label='y = x')

plt.xlabel("Normalized Euclidean OOD Distance")
plt.ylabel("Normalized Cosine OOD Distance")
plt.title("Parity Plot (Normalized): Euclidean vs Cosine OOD Distances")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save + show
plt.savefig(output_path, dpi=300)
plt.show()
print(f"✅ Normalized parity plot saved to: {output_path}")