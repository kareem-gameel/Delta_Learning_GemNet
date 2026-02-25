#!/usr/bin/env python3
"""Inspect bond-type and element-pair statistics from a directory of .mol2 files.

Designed for large datasets:
- Streams one file at a time.
- Parses only @<TRIPOS>ATOM and @<TRIPOS>BOND sections.
- Keeps bond labels exactly as strings (e.g., 1, 2, 3, ar, am, ...).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

SECTION_NONE = 0
SECTION_ATOM = 1
SECTION_BOND = 2
SECTION_OTHER = 3

ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")

# Full periodic-table metals; actual tracked metals are discovered as:
# observed_elements ∩ PERIODIC_METALS
PERIODIC_METALS: Set[str] = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho",
    "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb",
    "Bi", "Po", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es",
    "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl",
    "Mc", "Lv",
}


def iter_mol2_files(input_dir: Path) -> Iterator[Path]:
    """Yield .mol2 files recursively in stable sorted order."""
    for path in sorted(input_dir.rglob("*.mol2")):
        if path.is_file():
            yield path


def element_from_atom_type(atom_type: str) -> Optional[str]:
    """Extract element from MOL2 atom_type token (e.g., C.ar -> C, Ru.oh -> Ru)."""
    prefix = atom_type.strip().split(".", 1)[0]
    if ELEMENT_RE.match(prefix):
        return prefix
    return None


def parse_mol2_file(file_path: Path) -> Tuple[Dict[int, str], List[Tuple[int, int, str]], Counter]:
    """Parse ATOM and BOND sections from a single mol2 file.

    Returns:
        atom_elements: atom index -> element symbol
        bonds: list of (atom_i, atom_j, bond_type)
        parse_stats: counters for malformed lines
    """
    atom_elements: Dict[int, str] = {}
    bonds: List[Tuple[int, int, str]] = []
    parse_stats: Counter = Counter()

    section = SECTION_NONE

    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("@<TRIPOS>"):
                upper = line.upper()
                if upper.startswith("@<TRIPOS>ATOM"):
                    section = SECTION_ATOM
                elif upper.startswith("@<TRIPOS>BOND"):
                    section = SECTION_BOND
                else:
                    section = SECTION_OTHER
                continue

            if section == SECTION_ATOM:
                tokens = line.split()
                if len(tokens) < 6:
                    parse_stats["atom_lines_too_short"] += 1
                    continue

                try:
                    atom_idx = int(tokens[0])
                except ValueError:
                    parse_stats["atom_index_parse_error"] += 1
                    continue

                atom_type = tokens[5]
                elem = element_from_atom_type(atom_type)
                if elem is None:
                    parse_stats["atom_type_parse_error"] += 1
                    continue

                atom_elements[atom_idx] = elem

            elif section == SECTION_BOND:
                tokens = line.split()
                if len(tokens) < 4:
                    parse_stats["bond_lines_too_short"] += 1
                    continue

                try:
                    atom_i = int(tokens[1])
                    atom_j = int(tokens[2])
                except ValueError:
                    parse_stats["bond_atom_index_parse_error"] += 1
                    continue

                bond_type = tokens[3].strip()
                if not bond_type:
                    parse_stats["bond_type_missing"] += 1
                    continue

                bonds.append((atom_i, atom_j, bond_type))

    return atom_elements, bonds, parse_stats


def write_counter_csv(path: Path, header: List[str], rows: Iterable[Tuple]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect tmQM .mol2 bond/type/metal-coordination statistics."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing .mol2 files")
    parser.add_argument("output_dir", type=Path, help="Directory to write summary CSV files")
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional cap on number of .mol2 files to process",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist or is not a directory: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    bond_type_counts: Counter = Counter()
    element_pair_bond_type_counts: Counter = Counter()
    metal_coord_hist: Dict[str, Counter] = defaultdict(Counter)
    global_parse_stats: Counter = Counter()
    observed_elements: Set[str] = set()

    files_processed = 0
    total_bonds = 0

    for mol2_path in iter_mol2_files(input_dir):
        if args.max_files is not None and files_processed >= args.max_files:
            break

        atom_elements, bonds, parse_stats = parse_mol2_file(mol2_path)
        global_parse_stats.update(parse_stats)
        observed_elements.update(atom_elements.values())

        atom_degree: Counter = Counter()

        for atom_i, atom_j, bond_type in bonds:
            total_bonds += 1
            bond_type_counts[bond_type] += 1

            elem_i = atom_elements.get(atom_i)
            elem_j = atom_elements.get(atom_j)
            if elem_i is None or elem_j is None:
                global_parse_stats["bond_missing_atom_element"] += 1
            else:
                e1, e2 = sorted((elem_i, elem_j))
                element_pair_bond_type_counts[(e1, e2, bond_type)] += 1

            atom_degree[atom_i] += 1
            atom_degree[atom_j] += 1

        files_processed += 1

        # After degrees are known for this molecule, accumulate metal coordination counts.
        for atom_idx, elem in atom_elements.items():
            if elem in PERIODIC_METALS:
                coord_num = atom_degree.get(atom_idx, 0)
                metal_coord_hist[elem][coord_num] += 1

    # Write outputs
    bond_rows = sorted(
        bond_type_counts.items(),
        key=lambda x: (-x[1], x[0]),
    )
    write_counter_csv(
        output_dir / "bond_type_counts.csv",
        ["bond_type", "count"],
        bond_rows,
    )

    epbt_rows = sorted(
        ((e1, e2, bt, c) for (e1, e2, bt), c in element_pair_bond_type_counts.items()),
        key=lambda x: (-x[3], x[0], x[1], x[2]),
    )
    write_counter_csv(
        output_dir / "element_pair_bond_type_counts.csv",
        ["element_1", "element_2", "bond_type", "count"],
        epbt_rows,
    )

    observed_metals = sorted(observed_elements.intersection(PERIODIC_METALS))
    metal_rows = []
    for metal in observed_metals:
        for coord_num, count in sorted(metal_coord_hist[metal].items(), key=lambda x: x[0]):
            metal_rows.append((metal, coord_num, count))
    write_counter_csv(
        output_dir / "metal_coordination_histograms.csv",
        ["metal_element", "coordination_number", "count"],
        metal_rows,
    )

    # Console summary
    print(f"Files processed: {files_processed}")
    print(f"Total bonds counted: {total_bonds}")
    print(f"Observed elements: {len(observed_elements)} -> {', '.join(sorted(observed_elements))}")
    print(f"Observed metals: {len(observed_metals)} -> {', '.join(observed_metals)}")

    print("\nTop 10 bond types:")
    for bond_type, count in bond_rows[:10]:
        print(f"  {bond_type}: {count}")

    print("\nTop 20 element-pair x bond-type combinations:")
    for e1, e2, bt, count in epbt_rows[:20]:
        print(f"  ({e1}, {e2}, {bt}): {count}")

    if global_parse_stats:
        print("\nParse diagnostics:")
        for key, value in global_parse_stats.most_common():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
