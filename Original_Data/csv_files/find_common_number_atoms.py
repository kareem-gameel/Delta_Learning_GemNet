import pandas as pd

# Load data
tmqm_df = pd.read_csv("tmqm_mol_formulae.csv")
qm9_df = pd.read_csv("qm9_mol_formulae.csv")

# Get value counts
tmqm_counts = tmqm_df["number_of_atoms"].value_counts()
qm9_counts = qm9_df["number_of_atoms"].value_counts()

# Find intersection of atom counts
common_atom_counts = tmqm_counts.index.intersection(qm9_counts.index)

# For each common count, get the min of occurrences in both
joint_counts = {
    count: (tmqm_counts[count], qm9_counts[count])
    for count in common_atom_counts
}

# Find the atom count with the highest total occurrence (tmQM + QM9)
most_common = max(joint_counts.items(), key=lambda x: x[1][0] + x[1][1])
atom_count, (tmqm_freq, qm9_freq) = most_common

# Print result
print(f"🔁 Most common shared number of atoms: {atom_count}")
print(f" - Appears {tmqm_freq} times in tmQM")
print(f" - Appears {qm9_freq} times in QM9")