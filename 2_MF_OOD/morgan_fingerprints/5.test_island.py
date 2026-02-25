import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import re

# Load the OOD molecules CSV file
ood_mols = pd.read_csv("ood_mols.csv")

# Convert mol_ids in ood_mols to a set for fast lookup
ood_mol_ids = set(ood_mols['mol_id'])

# Load the tmQM molecule formulae CSV file
tmqm_formulas = pd.read_csv("../../Original_Data/Reference_correction/tmqm_mol_formulae.csv")

# Define the list of transition metals and lanthanides
transition_metals_and_lanthanides = set([
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag',
    'Cd', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg', 'Cn',
    'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og',  # Transition metals
    'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'  # Lanthanides
])


# Function to extract metal elements from molecular formula
def extract_metals_from_formula(formula):
    # Regular expression to find all element symbols in the formula (e.g., Ag, Fe, Zn, etc.)
    metal_elements = re.findall(r'([A-Z][a-z]?)', formula)

    # Filter to include only transition metals and lanthanides
    metals_in_formula = [metal for metal in metal_elements if metal in transition_metals_and_lanthanides]

    return metals_in_formula


# Initialize a list to store metals for the OOD molecules
ood_metals = []

# Iterate over OOD molecules
for mol_id in ood_mol_ids:
    # Find the corresponding molecular formula for the molecule
    formula = tmqm_formulas.loc[tmqm_formulas['mol_id'] == mol_id, 'formula'].values
    if formula:
        # Extract metals from the formula
        metals = extract_metals_from_formula(formula[0])
        ood_metals.extend(metals)

# Count the occurrences of each metal element
metal_counts = Counter(ood_metals)

# Get the total number of OOD molecules
total_ood_molecules = len(ood_mol_ids)

# If there are no metals found, the plot will be empty
if not metal_counts:
    print("No transition metal or lanthanide metals found in OOD molecules.")
else:
    # Plot the bar chart for metal elements count
    plt.figure(figsize=(10, 6))
    plt.bar(metal_counts.keys(), metal_counts.values(), color='skyblue', edgecolor='black')

    # Add title with the total number of OOD molecules
    plt.title(
        f"Count of Transition Metals and Lanthanide Elements in OOD Molecules\nTotal OOD Molecules: {total_ood_molecules}")

    plt.xlabel("Metal Element")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha='right')  # Rotate x-axis labels for better readability
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    # Save the figure to a file
    plt.savefig("transition_metals_and_lanthanides_in_ood_molecules.png")
    plt.show()