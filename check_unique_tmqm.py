import pandas as pd
from collections import defaultdict
import re

# Read CSV
df = pd.read_csv("Original_Data/csv_files/tmqm_mol_formulae.csv")

# Function to parse formula into atom counts
def parse_formula(formula):
    pattern = r'([A-Z][a-z]*)(\d*)'
    parsed = re.findall(pattern, formula)
    atom_dict = {}
    for element, count in parsed:
        atom_dict[element] = atom_dict.get(element, 0) + int(count or 1)
    return tuple(sorted(atom_dict.items()))

# Group mol_ids by composition
composition_to_ids = defaultdict(list)
for _, row in df.iterrows():
    mol_id = row['mol_id']
    formula = row['formula']
    key = parse_formula(formula)
    composition_to_ids[key].append(mol_id)

# Print all isomer groups and count them
isomer_group_count = 0
print("Molecular compositions shared by multiple mol_ids:\n")

for composition, ids in composition_to_ids.items():
    if len(ids) > 1:
        isomer_group_count += 1
        print(f"Composition {dict(composition)} → {len(ids)} molecules")
        print(f"mol_ids: {ids}\n")

print(f"\nTotal number of distinct isomer groups: {isomer_group_count}")