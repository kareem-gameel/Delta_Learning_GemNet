import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Load QM9 full (with formulas)
qm9 = pd.read_csv("../../../Original_Data/ref-corrected_data/qm9_dft_ref-corr_psi4.csv")

# Function to count atoms from formula string
def count_atoms(formula):
    matches = re.findall(r'([A-Z][a-z]*)(\d*)', formula)
    total = 0
    for _, num in matches:
        total += int(num) if num else 1
    return total

qm9["num_atoms"] = qm9["formula"].apply(count_atoms)

# Load islands
totE = pd.read_csv("totE_island.csv")
deltaE = pd.read_csv("deltaE_island.csv")

# Merge islands with QM9 to get atom counts
totE_merged = totE.merge(qm9[["mol_id", "num_atoms"]], on="mol_id", how="left")
deltaE_merged = deltaE.merge(qm9[["mol_id", "num_atoms"]], on="mol_id", how="left")

# ---- Statistical summary ----
print("\nStatistical summary (atom counts):")
print("QM9 full: count =", len(qm9),
      "mean =", qm9["num_atoms"].mean(),
      "min =", qm9["num_atoms"].min(),
      "max =", qm9["num_atoms"].max())

print("totE island: count =", len(totE_merged),
      "mean =", totE_merged["num_atoms"].mean(),
      "min =", totE_merged["num_atoms"].min(),
      "max =", totE_merged["num_atoms"].max())

print("ΔE island: count =", len(deltaE_merged),
      "mean =", deltaE_merged["num_atoms"].mean(),
      "min =", deltaE_merged["num_atoms"].min(),
      "max =", deltaE_merged["num_atoms"].max())

# ---- KDE plot ----
plt.figure(figsize=(8,6))
sns.kdeplot(totE_merged["num_atoms"], label="totE island", shade=True, alpha=0.5, color="orange")
sns.kdeplot(deltaE_merged["num_atoms"], label="ΔE island", shade=True, alpha=0.5, color="green")
plt.xlabel("Number of atoms")
plt.ylabel("Density")
plt.title("Atom count distributions (KDE)")
plt.legend()
plt.savefig("atom_count_kde_totE_vs_deltaE.png", dpi=300, bbox_inches="tight")
plt.show()