import pandas as pd
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv("true_vs_prediction.csv")

# Plot
plt.figure(figsize=(12, 6))
for col, color, label in zip([
    "totE_predicted", "xtb", "xtb+deltaE_predicted", "dft"],
        ["blue", "red", "green", "black"],
        ["totE_predicted", "xtb", "xtb+deltaE_predicted", "DFT (Reference)"]):
    plt.plot(df["mol_id"], df[col], marker="o", linestyle="-", color=color, label=label)

# Formatting
plt.xticks(rotation=90)
plt.ylabel("Energy (eV)")
plt.xlabel("Molecule ID")
plt.title("Comparison of Molecular Energy Predictions")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.savefig("line_plot.png")
plt.show()
