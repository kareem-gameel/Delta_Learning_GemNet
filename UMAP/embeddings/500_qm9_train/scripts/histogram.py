import pandas as pd
import matplotlib.pyplot as plt
import os

# Load distances
file_path = os.path.join("..", "tmqm_latentspace_avg_k15_euclidean_distances.csv")
df = pd.read_csv(file_path)

# Plot histogram of distances
plt.figure(figsize=(8, 5))
plt.hist(df["LatentSpace_OOD_Distance"], bins=150, color='steelblue', edgecolor='black', alpha=0.8)
plt.xlabel("Euclidean Distance to Nearest Neighbor")
plt.ylabel("Frequency")
plt.title("Distribution of Euclidean OOD Distances (Latent Space)")
plt.grid(True)
plt.tight_layout()
plt.show()