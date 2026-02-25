import csv
import re

# Initialize a dictionary to store atomic energies
atomic_energies = {}

# Define the path to the input and output files
input_file = '../xtb_standard_molecules_energies.csv'
output_file = '../xtb_standard_atomic_energies.csv'

# Define the order in which elements should be processed
elements_order = [
    'H', 'C', 'N', 'O', 'F', 'Cl', 'Br', 'I', 'P', 'S', 'B', 'Si', 'As', 'Se',  # Non-metals and metalloids
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',  # First-row transition metals
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',  # Second-row transition metals
    'La', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg'   # Third-row transition metals and others
]

# Function to correctly count the atoms in the formula
def count_atoms(formula, element):
    # Break the formula into components of elements and their counts
    pattern = re.findall(r'([A-Z][a-z]*)(\d*)', formula)
    total_count = 0
    for (el, count) in pattern:
        if el == element:
            if count == '':
                count = 1  # If no count is provided, assume 1 atom
            total_count += int(count)
    return total_count

# Read the CSV file and process the molecules
with open(input_file, 'r') as csvfile, open(output_file, 'w', newline='') as outfile:
    reader = csv.DictReader(csvfile)
    writer = csv.writer(outfile)

    # Write the header for the output file
    writer.writerow(['element', 'atomic_energy'])

    # Process the molecules based on the specified order
    for element in elements_order:
        for row in reader:
            if row['element'] == element:
                formula = row['formula']
                energy = float(row['energy'])

                print(f"Processing element: {element}, Formula: {formula}, Energy: {energy}")

                # Special case for hydrogen (H2 molecule)
                if element == 'H' and formula == 'H2':
                    atomic_energy = energy / 2
                    print(f"Calculated atomic energy for H: {atomic_energy}")
                else:
                    # Explicitly subtract the contributions of previously calculated elements
                    for atom, atom_energy in atomic_energies.items():
                        n_atoms = count_atoms(formula, atom)
                        energy_contribution = n_atoms * atom_energy
                        print(f"Subtracting {n_atoms} * {atom_energy} ({energy_contribution}) from energy")
                        energy -= energy_contribution

                    # Calculate the atomic energy for the current element
                    n_atoms = count_atoms(formula, element)
                    if n_atoms > 0:
                        atomic_energy = energy / n_atoms
                        print(f"Calculated atomic energy for {element}: {atomic_energy}")
                    else:
                        print(f"Error: No atoms of {element} found in formula {formula}. Skipping...")

                atomic_energies[element] = atomic_energy

                # Write the atomic energy to the output CSV file
                writer.writerow([element, atomic_energy])

        # Reset the reader to the beginning for the next element
        csvfile.seek(0)
        next(reader)  # Skip the header again

print(f'Atomic energies saved to {output_file}')