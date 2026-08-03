"""Precompute PubChem-style fingerprints for chemfp-free agent inference.

In the environment used for this project, chemfp 4.2 is available on Linux but
not Windows. Run this script on Linux, then copy the generated cache files with
the candidate pools to Windows. MoleculeSearcher will read the cached 881-bit
fingerprints when chemfp cannot be imported.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


try:
    import chemfp
except ImportError:
    chemfp = None


OUTPUT_CACHE_NAME = "pubchem_fingerprint_cache_881.csv"


def canonicalize_smiles(smiles):
    if pd.isna(smiles):
        return ""
    smiles = str(smiles).strip()
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True)


fptype = None


def get_fingerprint_type():
    global fptype
    if fptype is not None:
        return fptype
    if chemfp is None:
        raise RuntimeError(
            "chemfp is required to precompute PubChem fingerprints. "
            "Run this script in the environment where chemfp is available."
        )
    family = chemfp.get_fingerprint_family("ChemFP-Substruct-RDKit")
    fptype = family()
    return fptype


def pubchem_fingerprint_bits(smiles):
    fp = get_fingerprint_type().from_smistring(smiles)
    return "".join(format(byte, "08b")[::-1] for byte in fp)[:881]


def collect_unique_smiles(dataset_paths):
    unique_smiles = set()
    per_dataset = {}

    for path in dataset_paths:
        df = pd.read_csv(path)
        if "cation_smiles" not in df.columns or "anion_smiles" not in df.columns:
            raise ValueError(f"{path} must contain cation_smiles and anion_smiles columns")

        df["cation_canonical_smiles"] = df["cation_smiles"].map(canonicalize_smiles)
        df["anion_canonical_smiles"] = df["anion_smiles"].map(canonicalize_smiles)

        unique_smiles.update(s for s in df["cation_canonical_smiles"] if s)
        unique_smiles.update(s for s in df["anion_canonical_smiles"] if s)
        per_dataset[path] = df

    return sorted(unique_smiles), per_dataset


def is_input_dataset_csv(path):
    if path.suffix.lower() != ".csv":
        return False
    if path.name == OUTPUT_CACHE_NAME:
        return False
    if path.stem.endswith("_with_pubchem_fps"):
        return False
    if path.stem.endswith("_failed"):
        return False
    return True


def find_dataset_paths(dataset_dir):
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return []
    return sorted(path for path in dataset_dir.glob("*.csv") if is_input_dataset_csv(path))


def process_dataset_group(dataset_paths, out_path, write_dataset_copies=True, label="dataset group"):
    dataset_paths = [Path(path) for path in dataset_paths]
    if not dataset_paths:
        print(f"Skip {label}: no input CSV files found", flush=True)
        return

    print(f"\nProcessing {label}", flush=True)
    for path in dataset_paths:
        print(f"  input: {path}", flush=True)

    unique_smiles, per_dataset = collect_unique_smiles(dataset_paths)

    rows = []
    failed = []
    total = len(unique_smiles)
    print(f"Unique ion SMILES to fingerprint: {total}", flush=True)

    for idx, smiles in enumerate(unique_smiles, start=1):
        if idx == 1 or idx % 100 == 0 or idx == total:
            print(f"fingerprinting {idx}/{total}", flush=True)
        try:
            rows.append(
                {
                    "canonical_smiles": smiles,
                    "pubchem_fp_bits": pubchem_fingerprint_bits(smiles),
                }
            )
        except Exception as exc:
            failed.append({"canonical_smiles": smiles, "error": repr(exc)})

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp_df = pd.DataFrame(rows)
    fp_df.to_csv(out_path, index=False)
    print(f"Wrote fingerprint cache: {out_path} ({len(fp_df)} rows)", flush=True)

    if failed:
        failed_path = out_path.with_name(out_path.stem + "_failed.csv")
        pd.DataFrame(failed).to_csv(failed_path, index=False)
        print(f"Wrote failed SMILES: {failed_path} ({len(failed)} rows)", flush=True)

    if write_dataset_copies:
        fp_map = dict(zip(fp_df["canonical_smiles"], fp_df["pubchem_fp_bits"]))
        for path, df in per_dataset.items():
            df["cation_pubchem_fp_bits"] = df["cation_canonical_smiles"].map(fp_map)
            df["anion_pubchem_fp_bits"] = df["anion_canonical_smiles"].map(fp_map)
            copy_path = path.with_name(path.stem + "_with_pubchem_fps.csv")
            df.to_csv(copy_path, index=False)
            print(f"Wrote dataset copy: {copy_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate 881-bit PubChem-style fingerprint caches on a system with "
            "chemfp (normally Linux), for later agent use on systems without "
            "chemfp (for example Windows)."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Explicit CSV files with cation_smiles and anion_smiles columns. If omitted, process dataset directories.",
    )
    parser.add_argument(
        "--dataset-dirs",
        nargs="+",
        default=None,
        help=(
            "Candidate-profile directories to process independently. Each directory "
            "may contain initial_solvation_candidates.csv and "
            "deduplicated_il_candidates.csv."
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output cache CSV for --datasets mode. Directory mode writes pubchem_fingerprint_cache_881.csv inside each directory.",
    )
    parser.add_argument(
        "--write-dataset-copies",
        action="store_true",
        help="Also write *_with_pubchem_fps.csv copies of the input files.",
    )
    args = parser.parse_args()

    write_dataset_copies = args.write_dataset_copies

    if args.datasets:
        out_path = args.out or OUTPUT_CACHE_NAME
        process_dataset_group(
            args.datasets,
            out_path=out_path,
            write_dataset_copies=write_dataset_copies,
            label="explicit datasets",
        )
        return

    dataset_dirs = args.dataset_dirs
    if dataset_dirs is None:
        configured_root = os.getenv("AIONOPEDIA_CANDIDATE_DATA_DIR")
        if not configured_root:
            parser.error(
                "provide --datasets or --dataset-dirs, or set "
                "AIONOPEDIA_CANDIDATE_DATA_DIR"
            )
        root = Path(configured_root).expanduser()
        dataset_dirs = [root / "primary", root / "secondary"]

    for dataset_dir in dataset_dirs:
        dataset_dir = Path(dataset_dir)
        dataset_paths = find_dataset_paths(dataset_dir)
        process_dataset_group(
            dataset_paths,
            out_path=dataset_dir / OUTPUT_CACHE_NAME,
            write_dataset_copies=write_dataset_copies,
            label=str(dataset_dir),
        )


if __name__ == "__main__":
    main()
