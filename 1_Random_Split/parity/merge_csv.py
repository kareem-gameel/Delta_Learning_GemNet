import pandas as pd

# Load both CSVs
deltaE_df = pd.read_csv("deltaE_test_mol_ids.csv")
totE_df = pd.read_csv("totE_test_mol_ids.csv")

# Rename for clarity
deltaE_df.columns = ["mol_id"]
totE_df.columns = ["mol_id"]

# Add a source column to identify origin
deltaE_df["source"] = "deltaE"
totE_df["source"] = "totE"

# Add index to preserve order for join later (optional)
deltaE_df["idx"] = deltaE_df.index
totE_df["idx"] = totE_df.index

# Merge on mol_id using inner join to align them by molecule name
merged = pd.merge(deltaE_df, totE_df, on="mol_id", suffixes=("_deltaE", "_totE"))

# Save result
merged[["mol_id"]].to_csv("aligned_mol_ids.csv", index=False)

print("✅ Aligned mol_ids saved as 'aligned_mol_ids.csv'")