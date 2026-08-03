"""Generate the molecular-property dictionaries used for pretraining.

The four source CSV files are private and are intentionally not distributed
with this repository. Each CSV must contain exactly one column named
``smiles``. The files are loaded as pandas DataFrames. For every molecule,
this script computes the same 21 RDKit descriptors used to create the released
data and stores them as ``torch.float16`` tensors.

Generation never overwrites an existing output file. Use ``--verify-against``
to recompute the dictionaries in memory and compare them with an existing set
without writing anything.
"""

from __future__ import annotations

import argparse
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from tqdm import tqdm


DEFAULT_SOURCE_DIR = Path("pretrain")
DEFAULT_OUTPUT_DIR = Path("pretrain_newver")

SOURCE_FILES = {
    "cation": "pretrain_cation_smiles.csv",
    "anion": "pretrain_anion_smiles.csv",
    "solute": "pretrain_solute_smiles.csv",
    "organic_solvent": "pretrain_organic_solvent_smiles.csv",
}

OUTPUT_FILES = {
    "cation": "new_pretrain_cation_tensor.pkl",
    "anion": "new_pretrain_anion_tensor.pkl",
    "solute": "new_pretrain_solute_tensor.pkl",
    "organic_solvent": "new_pretrain_organic_solvent_tensor.pkl",
}

PROPERTY_DIMENSION = 21


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Directory containing the four private one-column SMILES CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the four generated PKL files.",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        metavar="DIRECTORY",
        help=(
            "Recompute and compare with four existing PKL files in DIRECTORY. "
            "This mode does not write any files."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )
    return parser.parse_args()


def load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def require_mapping(value: Any, path: Path) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected a mapping in {path}, got {type(value).__name__}")
    if not value:
        raise ValueError(f"Expected a non-empty mapping in {path}")
    if not all(isinstance(smiles, str) for smiles in value):
        raise TypeError(f"All keys in {path} must be SMILES strings")
    return value


def load_smiles_dataframe(path: Path) -> list[str]:
    # keep_default_na=False prevents valid strings such as "NA" from being
    # converted to missing values. No whitespace is stripped from SMILES.
    dataframe = pd.read_csv(path, dtype={"smiles": str}, keep_default_na=False)
    if list(dataframe.columns) != ["smiles"]:
        raise ValueError(
            f"Expected exactly one column named 'smiles' in {path}, "
            f"got {list(dataframe.columns)}"
        )
    if dataframe.empty:
        raise ValueError(f"Expected at least one SMILES row in {path}")

    smiles_column = dataframe["smiles"]
    missing_count = int(smiles_column.isna().sum())
    if missing_count:
        raise ValueError(f"Found {missing_count} missing SMILES values in {path}")

    empty_count = int((smiles_column == "").sum())
    if empty_count:
        raise ValueError(f"Found {empty_count} empty SMILES values in {path}")

    non_string_count = int(
        sum(not isinstance(smiles, str) for smiles in smiles_column)
    )
    if non_string_count:
        raise TypeError(f"Found {non_string_count} non-string SMILES values in {path}")

    duplicate_count = int(smiles_column.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate SMILES values in {path}")
    return smiles_column.tolist()


def smiles_to_tensor(smiles: str) -> torch.Tensor:
    """Convert one SMILES string to the original 21-dimensional descriptor."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")

    log_p, molar_refractivity = rdMolDescriptors.CalcCrippenDescriptors(molecule)
    features = np.array(
        [
            rdMolDescriptors.CalcNumHBA(molecule),
            rdMolDescriptors.CalcNumHBD(molecule),
            rdMolDescriptors.CalcNumRotatableBonds(molecule),
            rdMolDescriptors.CalcTPSA(molecule) / 10,
            rdMolDescriptors.CalcNumAtomStereoCenters(molecule),
            log_p,
            molar_refractivity / 10,
            rdMolDescriptors.CalcFractionCSP3(molecule),
            rdMolDescriptors.CalcNumRings(molecule),
            rdMolDescriptors.CalcNumHeterocycles(molecule),
            rdMolDescriptors.CalcNumAromaticRings(molecule),
            rdMolDescriptors.CalcNumAromaticHeterocycles(molecule),
            rdMolDescriptors.CalcNumSpiroAtoms(molecule) * 1000,
            rdMolDescriptors._CalcMolWt(molecule) / 100,
            rdMolDescriptors.CalcNumHeteroatoms(molecule),
            molecule.GetNumHeavyAtoms() / 10,
            Descriptors.Kappa1(molecule),
            Descriptors.Kappa2(molecule),
            Descriptors.Kappa3(molecule) / 1000,
            Descriptors.BalabanJ(molecule),
            Descriptors.BertzCT(molecule) / 100,
        ]
    )
    tensor = torch.tensor(features, dtype=torch.float16)
    if tensor.shape != (PROPERTY_DIMENSION,):
        raise RuntimeError(
            f"Expected {PROPERTY_DIMENSION} properties for {smiles!r}, "
            f"got shape {tuple(tensor.shape)}"
        )
    return tensor


def build_dictionary(
    smiles_values: Iterable[str],
    description: str,
    show_progress: bool,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for smiles in tqdm(
        smiles_values,
        desc=f"Processing {description}",
        disable=not show_progress,
    ):
        if smiles in result:
            continue
        result[smiles] = smiles_to_tensor(smiles)
    return result


def load_source_smiles(source_dir: Path) -> dict[str, list[str]]:
    paths = {role: source_dir / filename for role, filename in SOURCE_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required source files not found: {missing}")
    return {role: load_smiles_dataframe(path) for role, path in paths.items()}


def build_all_dictionaries(
    source_smiles: Mapping[str, list[str]],
    show_progress: bool,
) -> dict[str, dict[str, torch.Tensor]]:
    generated: dict[str, dict[str, torch.Tensor]] = {}
    for role in OUTPUT_FILES:
        values = source_smiles[role]
        print(f"{role}: {len(values):,} unique SMILES")
        generated[role] = build_dictionary(values, role, show_progress)
    return generated


def verify_dictionaries(
    generated: Mapping[str, Mapping[str, torch.Tensor]],
    verification_dir: Path,
) -> None:
    mismatched_elements_total = 0
    element_count_total = 0

    for role, filename in OUTPUT_FILES.items():
        path = verification_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Verification file not found: {path}")
        expected = require_mapping(load_pickle(path), path)
        actual = generated[role]

        missing = set(expected) - set(actual)
        extra = set(actual) - set(expected)
        if missing or extra:
            raise ValueError(
                f"{role} key mismatch: {len(missing)} missing and "
                f"{len(extra)} extra keys"
            )

        mismatched_molecules = 0
        mismatched_elements = 0
        max_absolute_difference = 0.0
        for smiles, actual_tensor in actual.items():
            expected_tensor = expected[smiles]
            if not isinstance(expected_tensor, torch.Tensor):
                raise TypeError(
                    f"Expected a torch.Tensor for {smiles!r} in {path}, "
                    f"got {type(expected_tensor).__name__}"
                )
            if expected_tensor.shape != actual_tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {smiles!r}: generated "
                    f"{tuple(actual_tensor.shape)}, existing {tuple(expected_tensor.shape)}"
                )
            if expected_tensor.dtype != actual_tensor.dtype:
                raise ValueError(
                    f"Dtype mismatch for {smiles!r}: generated "
                    f"{actual_tensor.dtype}, existing {expected_tensor.dtype}"
                )

            unequal = int(torch.count_nonzero(actual_tensor != expected_tensor))
            if unequal:
                mismatched_molecules += 1
                mismatched_elements += unequal
                difference = (actual_tensor.float() - expected_tensor.float()).abs()
                max_absolute_difference = max(
                    max_absolute_difference, float(difference.max())
                )

        element_count = len(actual) * PROPERTY_DIMENSION
        element_count_total += element_count
        mismatched_elements_total += mismatched_elements
        print(
            f"Verified {role}: {len(actual):,} molecules, "
            f"{element_count:,} values, {mismatched_molecules:,} mismatched "
            f"molecules, {mismatched_elements:,} mismatched values, "
            f"max abs diff {max_absolute_difference}"
        )

    if mismatched_elements_total:
        raise ValueError(
            f"Verification failed: {mismatched_elements_total:,} of "
            f"{element_count_total:,} values differ"
        )
    print(
        f"Verification passed: all {element_count_total:,} values match exactly. "
        "No files were written."
    )


def save_dictionaries_exclusively(
    generated: Mapping[str, Mapping[str, torch.Tensor]],
    output_dir: Path,
) -> None:
    output_paths = {
        role: output_dir / filename for role, filename in OUTPUT_FILES.items()
    }
    existing = [str(path) for path in output_paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output files: " + ", ".join(existing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    created_paths: list[Path] = []
    try:
        for role, path in output_paths.items():
            # Exclusive mode protects against an output appearing after the
            # preflight check. Track files immediately so a failed pickle dump
            # cannot leave a partial multi-file result behind.
            with path.open("xb") as file:
                created_paths.append(path)
                pickle.dump(generated[role], file)
            print(f"Saved {len(generated[role]):,} {role} entries to {path}")
    except Exception:
        for path in created_paths:
            path.unlink(missing_ok=True)
        raise


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    verification_dir = (
        args.verify_against.expanduser().resolve()
        if args.verify_against is not None
        else None
    )

    if verification_dir is None:
        existing_outputs = [
            output_dir / filename
            for filename in OUTPUT_FILES.values()
            if (output_dir / filename).exists()
        ]
        if existing_outputs:
            raise FileExistsError(
                "Refusing to overwrite existing output files: "
                + ", ".join(str(path) for path in existing_outputs)
            )

    source_smiles = load_source_smiles(source_dir)
    generated = build_all_dictionaries(source_smiles, not args.no_progress)

    if verification_dir is not None:
        verify_dictionaries(generated, verification_dir)
        return

    save_dictionaries_exclusively(generated, output_dir)


if __name__ == "__main__":
    main()
