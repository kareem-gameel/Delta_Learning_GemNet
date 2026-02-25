import pandas as pd

# File paths
true_energies_file = "../test_set/cctba_dimers_true_energies_with_deltaE.csv"
predictions_file = "../predictions/cctba_deltaE_predictions.csv"
output_file = "merged_cctba_dimers.csv"

# Load CSV files
true_energies_df = pd.read_csv(true_energies_file)
predictions_df = pd.read_csv(predictions_file)

# Merge on 'mol_id', keeping the order of predictions_df
merged_df = predictions_df.merge(true_energies_df, on='mol_id', how='left')

# Save the merged dataframe
merged_df.to_csv(output_file, index=False)

print(f"Merged file saved to {output_file}")