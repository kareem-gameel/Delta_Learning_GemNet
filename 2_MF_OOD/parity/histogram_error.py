import pandas as pd
import matplotlib.pyplot as plt
import os

# === Load the data ===
error_path = "totE_pairwise_error.csv"  # path to your file
df_error = pd.read_csv(error_path)

# === Calculate Mean Absolute Error ===
mean_abs_error = df_error["abs_error"].mean()

# === Plot the Histogram ===
plt.figure(figsize=(8, 6))
plt.hist(df_error["abs_error"], bins=30, color='steelblue', alpha=0.7, edgecolor='black')

# Labels and title
plt.xlabel("Absolute Error (Ha)")
plt.ylabel("Count")
plt.title("Distribution of Absolute Prediction Errors")

# Add legend with mean
plt.legend([f"Mean Abs Error = {mean_abs_error:.4f} Ha"])

# Grid and layout
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()

# Save if you want
# plt.savefig("error_distribution_histogram.png", dpi=300)

# Show
plt.show()