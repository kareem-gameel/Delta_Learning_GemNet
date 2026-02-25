import pandas as pd
import numpy as np
from ase.io import read
from ase.data import atomic_numbers
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from tqdm import tqdm

# === Input paths ===
csv_path = "../../Original_Data/ref-corrected_data/qm9_xtb_ref-corr.csv"
xyz_path = "../../Original_Data/xyz_files/qm9_curated.extxyz"

# === Load energy CSV ===
df = pd.read_csv(csv_path)
df = df.dropna(subset=["mol_id", "reference_corrected_energy"])
df["EnergyClass"] = df["reference_corrected_energy"].apply(lambda x: "Negative" if x < 0 else "Positive")
energy_lookup = dict(zip(df["mol_id"], df["EnergyClass"]))

# === Load XYZ molecules ===
atoms_list = read(xyz_path, index=":")

# === Initialize data storage ===
rows = []
elements_to_track = ["H", "C", "N", "O", "F"]

for atoms in tqdm(atoms_list):
    mol_id = atoms.info.get("mol_id")
    if mol_id not in energy_lookup:
        continue

    symbols = atoms.get_chemical_symbols()
    counts = Counter(symbols)

    total_atoms = len(symbols)
    heavy_atoms = sum(1 for s in symbols if s != "H")

    row = {
        "mol_id": mol_id,
        "EnergyClass": energy_lookup[mol_id],
        "TotalAtoms": total_atoms,
        "HeavyAtoms": heavy_atoms
    }

    # Add absolute and fractional counts
    for el in elements_to_track:
        row[f"{el}_count"] = counts.get(el, 0)
        row[f"{el}_frac"] = counts.get(el, 0) / total_atoms

    rows.append(row)

# === Convert to DataFrame and Save ===
desc_df = pd.DataFrame(rows)
desc_df.to_csv("qm9_xtb_elemental_characterization.csv", index=False)

# === Plotting ===
sns.set_theme(style="whitegrid", context="talk")

def plot_box(var, label):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="EnergyClass", y=var, data=desc_df)
    plt.title(f"{label} by Energy Class")
    plt.tight_layout()
    plt.savefig(f"{var}_energyclass_comparison.png", dpi=300)
    plt.close()

for el in elements_to_track:
    plot_box(f"{el}_frac", f"Fraction of {el}")

plot_box("HeavyAtoms", "Number of Heavy Atoms")
plot_box("TotalAtoms", "Total Atom Count")

print("✅ Analysis complete. CSV + plots saved.")