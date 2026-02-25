import pandas as pd
import matplotlib.pyplot as plt
import os

# Set working paths
base_dir = os.path.dirname(os.path.dirname(__file__))
euclidean_path = os.path.join(base_dir, "tmqm_latentspace_euclidean_distances.csv")
cosine_path = os.path.join(base_dir, "tmqm_latentspace_cosine_distances.csv")
output_path = os.path.join(base_dir, "png_files", "parity_plot_latentspace_distances.png")

# Load both distance files
df_euc = pd.read_csv(euclidean_path)
df_cos = pd.read_csv(cosine_path)

# Merge on mol_id
df_merged = pd.merge(df_euc, df_cos, on="mol_id")

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(
    df_merged["LatentSpace_OOD_Distance_x"],  # Euclidean
    df_merged["LatentSpace_OOD_Distance_y"],  # Cosine
    alpha=0.7,
    s=20,
    edgecolors='k'
)

plt.xlabel("Euclidean OOD Distance (Latent Space)")
plt.ylabel("Cosine OOD Distance (Latent Space)")
plt.title("Parity Plot: Euclidean vs Cosine OOD Distances")
plt.grid(True)
plt.tight_layout()

# Save + show
plt.savefig(output_path, dpi=300)
plt.show()
print(f"✅ Parity plot saved to: {output_path}")