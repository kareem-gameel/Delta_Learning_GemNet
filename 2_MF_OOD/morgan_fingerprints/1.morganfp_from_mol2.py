import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from os import listdir
from os.path import isfile, join

structure_dir = "../../Original_Data/tmqm_mol2_files"
files = [f for f in listdir(structure_dir) if isfile(join(structure_dir, f))]

mol2_files = [f for f in files if f.endswith('.mol2')]

fpgen = AllChem.GetMorganGenerator(radius=2)

ids = []
fps = []
failed_to_load = 0
failed_sanitization = 0

for file in mol2_files:
    mol_path = f"{structure_dir}/{file}"
    mol = Chem.MolFromMol2File(mol_path, removeHs=False)

    if mol is None:
        print(f"❌ Failed to load {file}")
        failed_to_load += 1
        continue

    try:
        Chem.SanitizeMol(mol)
        fp = np.array(fpgen.GetFingerprint(mol))
        ids.append(file.removesuffix(".mol2"))
        fps.append(fp)
    except Exception as e:
        print(f"⚠️ Skipping {file} due to sanitization error: {e}")
        failed_sanitization += 1

df = pd.DataFrame({"mol_id": ids, "morgan_fp": fps})
df.to_parquet("tmqm_morganFP.parquet")

print(f"\n✅ Saved {len(ids)} valid fingerprints to tmqm_morganFP.parquet")
print(f"❌ Failed to load: {failed_to_load} molecules")
print(f"⚠️ Failed sanitization: {failed_sanitization} molecules")