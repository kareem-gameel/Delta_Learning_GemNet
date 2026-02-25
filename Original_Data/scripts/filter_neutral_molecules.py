import pandas as pd
from ase.io import read

# === File Paths ===
xyz_file = "../xyz_files/tmQM_centered.extxyz"
csv_file = "../csv_files/tmQM_y.csv"
dft_corr_file = "../ref-corrected_data/tmqm_dft_ref-corr.csv"
xtb_corr_file = "../ref-corrected_data/tmqm_xtb_ref-corr.csv"

# === Step 1: Extract Charges from XYZ File ===
neutral_molecules = []
charges = {}  # Dictionary to store mol_id: charge

# Read XYZ file (ASE handles extended XYZ format correctly)
atoms_list = read(xyz_file, index=":")

for atoms in atoms_list:
    comment_line = atoms.info  # Metadata from extended XYZ
    mol_id = comment_line.get("CSD_code", None)  # Still named CSD_code in XYZ
    charge = int(comment_line.get("q", 999))  # Default 999 for unexpected cases

    if mol_id is not None:
        charges[mol_id] = charge
        if charge == 0:
            neutral_molecules.append(mol_id)

# === Step 2: Append Charge Info to tmQM_y.csv ===
df_y = pd.read_csv(csv_file, delimiter=";")
df_y["Charge"] = df_y["CSD_code"].map(charges)  # Map extracted charge data
df_y.rename(columns={"CSD_code": "mol_id"}, inplace=True)  # Make it consistent
df_y.to_csv("xyz_files/tmQM_y_with_charge.csv", index=False, sep=";")

# === Step 3: Filter Reference-Corrected Files to Keep Only Neutral Molecules ===
for file_path, output_path in [
    (dft_corr_file, "ref-corrected_data/tmqm_dft_ref-corr_neutral.csv"),
    (xtb_corr_file, "ref-corrected_data/tmqm_xtb_ref-corr_neutral.csv")
]:
    df_corr = pd.read_csv(file_path)
    df_filtered = df_corr[df_corr["mol_id"].isin(neutral_molecules)]
    df_filtered.to_csv(output_path, index=False)

print("Process complete! Neutral-only datasets are saved with mol_id.")