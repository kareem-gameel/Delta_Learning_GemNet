import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem.rdmolops import GetFormalCharge

# --- Setup ---
sns.set(style="whitegrid")
structure_dir = "../../Original_Data/tmqm_mol2_files"

ood_df = pd.read_csv("ood_mols.csv")
ood_ids = set(ood_df["mol_id"])

# Load the full Morgan fingerprint database to get all mol_ids
df_fp = pd.read_parquet("tmqm_morganFP_neutral.parquet")
all_ids = set(df_fp["mol_id"])
id_ids = all_ids - ood_ids

# --- Containers ---
def is_metal(atom):
    Z = atom.GetAtomicNum()
    return (21 <= Z <= 30) or (39 <= Z <= 48) or (57 <= Z <= 80)

metal_map = {}
mw_map = {}
heavy_atom_map = {}
ring_count_map = {}
metal_degree_map = {}

for mol_id in all_ids:
    path = f"{structure_dir}/{mol_id}.mol2"
    mol = Chem.MolFromMol2File(path, removeHs=False)
    if mol is None:
        continue

    # Central metal atom (first metal found)
    metal = None
    metal_deg = None
    for atom in mol.GetAtoms():
        if is_metal(atom):
            metal = atom.GetSymbol()
            metal_deg = atom.GetDegree()
            break
    metal_map[mol_id] = metal
    metal_degree_map[mol_id] = metal_deg

    # Other properties
    mw_map[mol_id] = Descriptors.MolWt(mol)
    heavy_atom_map[mol_id] = mol.GetNumHeavyAtoms()
    ring_count_map[mol_id] = mol.GetRingInfo().NumRings()

# --- Convert to DataFrames ---
def make_df(ids):
    return pd.DataFrame({
        "mol_id": list(ids),
        "metal": [metal_map.get(i) for i in ids],
        "mw": [mw_map.get(i) for i in ids],
        "heavy_atoms": [heavy_atom_map.get(i) for i in ids],
        "rings": [ring_count_map.get(i) for i in ids],
        "metal_degree": [metal_degree_map.get(i) for i in ids]
    })

df_ood = make_df(ood_ids).dropna()
df_id = make_df(id_ids).dropna()

# --- Metal Distribution ---
fig, ax = plt.subplots(figsize=(8, 4))
ood_metal_counts = df_ood["metal"].value_counts(normalize=True).sort_index()
id_metal_counts = df_id["metal"].value_counts(normalize=True).sort_index()
pd.DataFrame({"OOD": ood_metal_counts, "Train": id_metal_counts}).fillna(0).plot.bar(ax=ax)
ax.set_title("Metal Center Distribution (Fractional)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("metal_distribution_comparison.png")

# --- Property Distributions ---
def plot_hist(prop, title, xlabel, filename):
    plt.figure(figsize=(7, 4))
    sns.kdeplot(df_id[prop], label="Train", fill=True)
    sns.kdeplot(df_ood[prop], label="OOD", fill=True)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)

plot_hist("mw", "Molecular Weight Distribution", "MW (g/mol)", "ood_characterization_plots/mw_comparison.png")
plot_hist("heavy_atoms", "Heavy Atom Count Distribution", "# Heavy Atoms",
          "ood_characterization_plots/heavy_atoms_comparison.png")
plot_hist("rings", "Ring Count Distribution", "# Rings", "ood_characterization_plots/ring_count_comparison.png")
plot_hist("metal_degree", "Metal Atom Degree", "Coordination Number (proxy)",
          "ood_characterization_plots/metal_coordination_comparison.png")

# --- Visualize Example Molecules ---
example_ood = list(df_ood["mol_id"].sample(6))
mols = []
for mol_id in example_ood:
    path = f"{structure_dir}/{mol_id}.mol2"
    mol = Chem.MolFromMol2File(path, removeHs=False)
    if mol:
        mols.append(mol)

img = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(250, 250),
                           legends=[f"OID: {m.GetProp('_Name')}" if m.HasProp('_Name') else mol_id for m, mol_id in zip(mols, example_ood)])
img.save("example_ood_molecules.png")
print("✅ All characterization plots and images saved.")