import os
from ase.io import read
from openbabel import pybel

# === Paths ===
xyz_file = "../xyz_files/qm9_curated.extxyz"
mol2_dir = "../qm9_mol2_files_ob"
os.makedirs(mol2_dir, exist_ok=True)

# === Load with ASE ===
print("🔹 Loading molecules...")
mols = read(xyz_file, ":")
print(f"✅ Loaded {len(mols)} molecules.")

# === Conversion loop ===
converted, failed = 0, 0
for i, mol in enumerate(mols):
    try:
        xyz_str = f"{len(mol)}\n\n"
        for atom, pos in zip(mol.get_chemical_symbols(), mol.get_positions()):
            xyz_str += f"{atom} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n"

        obmol = pybel.readstring("xyz", xyz_str)
        obmol.addh()  # Add hydrogens
        obmol.make3D()

        out_path = os.path.join(mol2_dir, f"qm9_{i}.mol2")
        obmol.write("mol2", out_path, overwrite=True)
        assert os.path.isfile(out_path)

        converted += 1
        if i % 100 == 0:
            print(f"Progress: {i} molecules → {converted} written, {failed} failed")

    except Exception as e:
        print(f"❌ [{i}] Failed: {e}")
        failed += 1

print(f"\n✅ Done. {converted} converted, {failed} failed.")
print(f"📂 MOL2 files saved in: {mol2_dir}")