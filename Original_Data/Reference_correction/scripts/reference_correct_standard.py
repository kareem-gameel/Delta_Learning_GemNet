import os
import csv
import re
import pandas as pd

# Function to load atomic reference energies from a CSV file
def load_reference_energies(file_path):
    ref_energies = {}
    with open(file_path, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            if len(row) == 2:  # Ensure the row has the correct number of columns
                element, energy = row
                ref_energies[element] = float(energy)
            else:
                print(f"Skipping invalid row in {file_path}: {row}")
    return ref_energies

# Function to load molecular formulas from a CSV file
def load_molecular_formulas(file_path):
    mol_formulas = {}
    with open(file_path, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            mol_id, formula = row
            mol_formulas[mol_id] = formula
    return mol_formulas

# Function to count occurrences of each element in a chemical formula
def count_elements_from_formula(formula):
    element_counts = {}
    matches = re.findall(r'([A-Z][a-z]*)(\d*)', formula)
    for (element, count) in matches:
        element_counts[element] = element_counts.get(element, 0) + (int(count) if count else 1)
    return element_counts

# Function to calculate and write reference-corrected energies to a CSV file
def calculate_reference_corrected_energies(input_csv, output_csv, ref_energies, mol_formulas):
    electronic_energies = pd.read_csv(input_csv)

    with open(output_csv, 'w', newline='') as csvfile:
        csvwriter = csv.writer(csvfile)
        csvwriter.writerow(['mol_id', 'formula', 'energy', 'reference_corrected_energy'])

        for _, row in electronic_energies.iterrows():
            mol_id = row['mol_id']
            electronic_e = float(row['energy'])
            formula = mol_formulas.get(mol_id, "")
            if formula:
                element_counts = count_elements_from_formula(formula)
                try:
                    reference_energy = sum(ref_energies[element] * count for element, count in element_counts.items())
                    reference_corrected_energy = electronic_e - reference_energy
                    csvwriter.writerow([mol_id, formula, electronic_e, reference_corrected_energy])
                except KeyError as e:
                    print(f"Missing reference energy for element {e} in molecule {mol_id} with formula {formula}")

    print(f"Reference-corrected energies have been written to {output_csv}")

# Main processing function
def process_dataset(input_csv, output_csv, ref_energies_file, formula_file):
    ref_energies = load_reference_energies(ref_energies_file)
    mol_formulas = load_molecular_formulas(formula_file)
    calculate_reference_corrected_energies(input_csv, output_csv, ref_energies, mol_formulas)

# Example usage
input_csv = "../Original_Data/xyz_files/tmqm_xtb_energies.csv"
formula_file = '../tmqm_mol_formulae.csv'
ref_energies_file = '../xtb_standard_atomic_energies.csv'
output_csv = '../Original_Data/ref-corrected_data/tmqm_xtb_ref-corr.csv'


process_dataset(input_csv, output_csv, ref_energies_file, formula_file)