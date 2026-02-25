import pandas as pd

# Load data
tmqm_df = pd.read_csv("tmqm_mol_formulae.csv")
qm9_df = pd.read_csv("qm9_mol_formulae.csv")

# Filter for molecules with exactly 19 atoms
tmqm_19 = tmqm_df[tmqm_df["number_of_atoms"] == 19][["mol_id", "formula", "number_of_atoms"]]
qm9_19 = qm9_df[qm9_df["number_of_atoms"] == 19][["mol_id", "formula", "number_of_atoms"]]

# Save to CSV
tmqm_19.to_csv("tmqm_19.csv", index=False)
qm9_19.to_csv("qm9_19.csv", index=False)

print(f"✅ Saved: {len(tmqm_19)} tmQM molecules → tmqm_19.csv")
print(f"✅ Saved: {len(qm9_19)} QM9 molecules → qm9_19.csv")