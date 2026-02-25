import pandas as pd

# Paths to input and output files
input_csv = "../ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"
output_csv = "../lmdb_generation_data/tmqm_dft_ref-corr_neutral_energies.csv"

# Load the CSV file
df = pd.read_csv(input_csv)

# Select 'mol_id', 'formula', and rename 'reference_corrected_energy' to 'energy'
df_filtered = df[['mol_id', 'formula', 'reference_corrected_energy']].rename(columns={'reference_corrected_energy': 'energy'})

# Save to new CSV file
df_filtered.to_csv(output_csv, index=False)

print(f"✅ File saved: {output_csv}")