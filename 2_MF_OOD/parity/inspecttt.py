import pandas as pd

# Load the CSV files
dft_df = pd.read_csv("../../Original_Data/ref-corrected_data/tmqm_dft_ref-corr.csv")
xtb_df = pd.read_csv("../../Original_Data/ref-corrected_data/tmqm_xtb_ref-corr.csv")

# Print column headers and data types
print("DFT CSV Columns:", dft_df.columns.tolist())
print("xTB CSV Columns:", xtb_df.columns.tolist())

print("\nDFT mol_id sample and dtype:")
print(dft_df['mol_id'].head())
print(dft_df['mol_id'].dtype)

print("\nxTB mol_id sample and dtype:")
print(xtb_df['mol_id'].head())
print(xtb_df['mol_id'].dtype)

import numpy as np

# Load the NPZ file
ood_npz = np.load("../predictions/deltaE_ood_test_predictions.npz")

# Extract and inspect IDs
ids = ood_npz['ids']
print("NPZ IDs sample:", ids[:5])
print("NPZ IDs dtype:", ids.dtype)