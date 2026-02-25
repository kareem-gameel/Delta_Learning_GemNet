import pandas as pd

# Load the CSV
df = pd.read_csv("qm9_mol_formulae.csv")

# Count number of molecules per atom count
atom_counts = df["number_of_atoms"].value_counts().sort_index()

# Print results
for n_atoms, count in atom_counts.items():
    print(f"{n_atoms} atoms: {count} molecules")