import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os

# === Setup ===
sns.set_theme(style="whitegrid", context="talk")
mol2_dir = "../../Original_Data/tmqm_mol2_files/"
csv_path = "../../Original_Data/ref-corrected_data/tmqm_xtb_ref-corr_neutral.csv"

# === Load Data ===
df = pd.read_csv(csv_path)
df = df.dropna(subset=["mol_id", "reference_corrected_energy"])

# Split by energy sign
df["EnergyClass"] = df["reference_corrected_energy"].apply(lambda x: "Negative" if x < 0 else "Positive")

# === Descriptor containers ===
desc_data = {
    "mol_id": [],
    "EnergyClass": [],
    "MolWt": [],
    "TPSA": [],
    "NumRings": [],
    "LogP": [],
    "HeavyAtoms": [],
    "AromaticProportion": [],
    "Metal": [],
    "MetalCoordination": [],
}

def is_metal(atom):
    z = atom.GetAtomicNum()
    return (21 <= z <= 30) or (39 <= z <= 48) or (57 <= z <= 80)

# === Descriptor extraction ===
for _, row in tqdm(df.iterrows(), total=len(df)):
    mol_id = row["mol_id"]
    energy_class = row["EnergyClass"]
    mol_path = os.path.join(mol2_dir, f"{mol_id}.mol2")

    if not os.path.isfile(mol_path):
        continue

    mol = Chem.MolFromMol2File(mol_path, removeHs=False)
    if mol is None:
        continue

    try:
        mw = Descriptors.MolWt(mol)
        tpsa = Descriptors.TPSA(mol)
        logp = Descriptors.MolLogP(mol)
        num_rings = mol.GetRingInfo().NumRings()
        heavy_atoms = mol.GetNumHeavyAtoms()
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
        aromatic_ratio = aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0

        metal = None
        metal_deg = None
        for atom in mol.GetAtoms():
            if is_metal(atom):
                metal = atom.GetSymbol()
                metal_deg = atom.GetDegree()
                break

        # Append
        desc_data["mol_id"].append(mol_id)
        desc_data["EnergyClass"].append(energy_class)
        desc_data["MolWt"].append(mw)
        desc_data["TPSA"].append(tpsa)
        desc_data["LogP"].append(logp)
        desc_data["NumRings"].append(num_rings)
        desc_data["HeavyAtoms"].append(heavy_atoms)
        desc_data["AromaticProportion"].append(aromatic_ratio)
        desc_data["Metal"].append(metal)
        desc_data["MetalCoordination"].append(metal_deg)

    except Exception as e:
        print(f"Failed on {mol_id}: {e}")
        continue

# === Convert to DataFrame and Save ===
desc_df = pd.DataFrame(desc_data)
desc_df.to_csv("xtb_ref_corrected_mol2_analysis.csv", index=False)

# === Plotting ===
def plot_box(var, title, ylabel):
    subset = desc_df[["EnergyClass", var]].dropna()
    if subset["EnergyClass"].nunique() < 2:
        print(f"⚠️ Skipping {var}: not enough valid classes")
        return
    plt.figure(figsize=(10, 6))
    sns.boxplot(x="EnergyClass", y=var, data=subset)
    plt.title(f"{title} by Energy Class")
    plt.ylabel(ylabel)
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(f"{var}_energyclass_comparison.png", dpi=300)
    plt.close()

plot_box("MolWt", "Molecular Weight", "MW (g/mol)")
plot_box("TPSA", "Topological Polar Surface Area", "TPSA (Å²)")
plot_box("LogP", "LogP (Hydrophobicity)", "LogP")
plot_box("NumRings", "Ring Count", "# Rings")
plot_box("AromaticProportion", "Aromatic Atom Ratio", "Aromatic Fraction")
plot_box("HeavyAtoms", "Heavy Atom Count", "# Heavy Atoms")
plot_box("MetalCoordination", "Metal Coordination", "Degree of Central Metal")

# === Metal distribution plot ===
metal_counts = desc_df.dropna(subset=["Metal"])
if not metal_counts.empty:
    metal_dist = (
        metal_counts.groupby(["EnergyClass", "Metal"]).size().unstack(fill_value=0)
    )
    metal_dist = metal_dist.divide(metal_dist.sum(axis=1), axis=0)

    metal_dist.T.plot.bar(figsize=(12, 6))
    plt.title("Metal Distribution by Energy Class (Fractional)")
    plt.ylabel("Fraction")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig("metal_distribution_energyclass.png", dpi=300)
    plt.close()

print("✅ Analysis complete. Results saved to CSV and all plots saved.")