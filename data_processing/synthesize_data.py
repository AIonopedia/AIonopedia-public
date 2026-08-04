"""Build the 2.8M Qwen pretraining prompt/label archive.

The private source files are intentionally not distributed with this code. The
script expects four SMILES-to-property dictionaries and ``2.8m_simple.csv`` in
``--data-dir``. Each dictionary is standardized independently, matching the
procedure used to create the released pretraining checkpoint.

The generated NPZ contains:

* ``prompts``: an object array with 2.8M Qwen-style prompt strings;
* ``labels``: a float64 array of shape ``(2_800_000, 68)``.

The 68 label dimensions are three 21-dimensional molecular-property vectors,
one temperature value (kelvin / 1000), and a four-dimensional task one-hot
vector. Labels are written through a temporary memory-mapped array so the
1.5 GB label matrix is not held in RAM as a Python list.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import pickle
import tempfile
from pathlib import Path
from typing import Mapping

import numpy as np
from sklearn.preprocessing import StandardScaler


DEFAULT_DATA_DIR = Path("pretrain_newver")
DEFAULT_OUTPUT_NAME = "simple_prompts_and_labels_2.8m_68dim_norm_qwen.npz"

PKL_FILES = {
    "cation": "new_pretrain_cation_tensor.pkl",
    "anion": "new_pretrain_anion_tensor.pkl",
    "solute": "new_pretrain_solute_tensor.pkl",
    "solvent": "new_pretrain_organic_solvent_tensor.pkl",
}
CSV_NAME = "2.8m_simple.csv"

CSV_COLUMNS = (
    "Cation_SMILES",
    "Anion_SMILES",
    "Solute_SMILES",
    "Solvent_SMILES",
    "Temperature",
)
TASK_ONE_HOT = np.eye(4, dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the four private PKL files and 2.8m_simple.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output NPZ path. Defaults to "
            "<data-dir>/simple_prompts_and_labels_2.8m_68dim_norm_qwen.npz."
        ),
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Validate inputs and print boundary prompts without writing an NPZ.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Print progress after this many rows; use 0 to disable progress output.",
    )
    return parser.parse_args()


def load_and_normalize_dictionary(pkl_path: Path) -> tuple[dict[str, np.ndarray], int]:
    """Load one private dictionary and standardize each feature independently."""
    with pkl_path.open("rb") as file:
        raw_mapping = pickle.load(file)

    if not isinstance(raw_mapping, Mapping) or not raw_mapping:
        raise ValueError(f"Expected a non-empty mapping in {pkl_path}")

    keys = list(raw_mapping.keys())
    raw_vectors = np.stack([np.asarray(raw_mapping[key]) for key in keys], axis=0)
    if raw_vectors.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional property matrix in {pkl_path}, "
            f"got shape {raw_vectors.shape}"
        )

    normalized_vectors = StandardScaler().fit_transform(raw_vectors)
    if not np.isfinite(normalized_vectors).all():
        raise ValueError(f"Normalization produced non-finite values for {pkl_path}")

    feature_dim = normalized_vectors.shape[1]
    normalized_mapping = {
        key: normalized_vectors[index] for index, key in enumerate(keys)
    }

    # Drop the original tensors before loading the next private dictionary.
    del raw_mapping, raw_vectors, normalized_vectors, keys
    gc.collect()
    return normalized_mapping, feature_dim


def count_csv_rows(csv_path: Path) -> int:
    """Count data rows without loading the 176 MB CSV into a DataFrame."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        row_count = sum(1 for _ in file) - 1
    if row_count <= 0:
        raise ValueError(f"No data rows found in {csv_path}")
    return row_count


def validate_csv_header(fieldnames: list[str] | None, csv_path: Path) -> None:
    missing = [name for name in CSV_COLUMNS if not fieldnames or name not in fieldnames]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")


def require_vector(
    smiles: str,
    mapping: Mapping[str, np.ndarray],
    molecule_role: str,
    row_index: int,
) -> np.ndarray:
    """Return a vector and fail loudly instead of silently creating a bad label."""
    if not smiles.strip():
        raise ValueError(f"Missing {molecule_role} SMILES at CSV row {row_index}")
    try:
        return mapping[smiles]
    except KeyError as error:
        raise KeyError(
            f"{molecule_role} SMILES at CSV row {row_index} is absent from its PKL: "
            f"{smiles!r}"
        ) from error


def format_temperature(raw_temperature: str, row_index: int) -> tuple[str, float]:
    if not raw_temperature:
        raise ValueError(f"Missing temperature at CSV row {row_index}")
    value = float(raw_temperature)
    # The original pandas-based generator interpolated a float into the prompt.
    return str(value), value / 1000.0


def build_prompt_and_label(
    row_index: int,
    row: Mapping[str, str],
    rows_per_category: int,
    feature_dim: int,
    dictionaries: Mapping[str, Mapping[str, np.ndarray]],
) -> tuple[str, np.ndarray, int]:
    """Create one Qwen prompt and its 68-dimensional normalized label."""
    # Preserve molecule strings byte-for-byte. A few source SMILES contain
    # trailing spaces, and the original pandas generator kept them both in the
    # prompt and in the dictionary lookup. Stripping here would change 58 of
    # the 2.8M released prompts.
    cation = row.get("Cation_SMILES") or ""
    anion = row.get("Anion_SMILES") or ""
    solute = row.get("Solute_SMILES") or ""
    solvent = row.get("Solvent_SMILES") or ""
    temperature = (row.get("Temperature") or "").strip()

    zeros = np.zeros(feature_dim, dtype=np.float64)
    category = row_index // rows_per_category

    if category == 0:
        temperature_text, temperature_value = format_temperature(temperature, row_index)
        solute_vector = require_vector(solute, dictionaries["solute"], "solute", row_index)
        solvent_vector = require_vector(
            solvent, dictionaries["solvent"], "solvent", row_index
        )
        prompt = (
            f"solute {solute} temperature {temperature_text}K solvent {solvent}"
        )
        features = np.concatenate(
            [solute_vector, solvent_vector, zeros, [temperature_value]]
        )
    elif category == 1:
        temperature_text, temperature_value = format_temperature(temperature, row_index)
        solute_vector = require_vector(solute, dictionaries["solute"], "solute", row_index)
        cation_vector = require_vector(cation, dictionaries["cation"], "cation", row_index)
        anion_vector = require_vector(anion, dictionaries["anion"], "anion", row_index)
        prompt = (
            f"solute {solute} temperature {temperature_text}K "
            f"cation {cation} anion {anion}"
        )
        features = np.concatenate(
            [solute_vector, cation_vector, anion_vector, [temperature_value]]
        )
    elif category == 2:
        temperature_text, temperature_value = format_temperature(temperature, row_index)
        cation_vector = require_vector(cation, dictionaries["cation"], "cation", row_index)
        anion_vector = require_vector(anion, dictionaries["anion"], "anion", row_index)
        prompt = f"temperature {temperature_text}K cation {cation} anion {anion}"
        features = np.concatenate(
            [zeros, cation_vector, anion_vector, [temperature_value]]
        )
    elif category == 3:
        cation_vector = require_vector(cation, dictionaries["cation"], "cation", row_index)
        anion_vector = require_vector(anion, dictionaries["anion"], "anion", row_index)
        prompt = f"cation {cation} anion {anion}"
        features = np.concatenate([zeros, cation_vector, anion_vector, [0.0]])
    else:
        raise ValueError(
            f"CSV row {row_index} falls outside the expected four equal categories"
        )

    one_hot = TASK_ONE_HOT[category]
    label = np.concatenate([features, one_hot]).astype(np.float64, copy=False)
    return prompt, label, category


def load_normalized_dictionaries(data_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    dictionaries: dict[str, dict[str, np.ndarray]] = {}
    feature_dims: dict[str, int] = {}
    for role, filename in PKL_FILES.items():
        mapping, feature_dim = load_and_normalize_dictionary(data_dir / filename)
        dictionaries[role] = mapping
        feature_dims[role] = feature_dim
        print(f"Loaded and normalized {role}: {len(mapping):,} molecules x {feature_dim} features")

    if len(set(feature_dims.values())) != 1:
        raise ValueError(f"The four PKL feature dimensions do not match: {feature_dims}")
    return dictionaries, next(iter(feature_dims.values()))


def inspect_inputs(
    csv_path: Path,
    row_count: int,
    rows_per_category: int,
    feature_dim: int,
    dictionaries: Mapping[str, Mapping[str, np.ndarray]],
) -> None:
    """Print only category-boundary examples; do not create or modify data files."""
    sample_indices = {
        0,
        rows_per_category - 1,
        rows_per_category,
        2 * rows_per_category - 1,
        2 * rows_per_category,
        3 * rows_per_category - 1,
        3 * rows_per_category,
        row_count - 1,
    }
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        validate_csv_header(reader.fieldnames, csv_path)
        for row_index, row in enumerate(reader):
            # Every row is validated.
            prompt, label, category = build_prompt_and_label(
                row_index,
                row,
                rows_per_category,
                feature_dim,
                dictionaries,
            )

            # Only selected boundary rows are printed.
            if row_index in sample_indices:
                print(
                    f"row={row_index:,} category={category} "
                    f"label_shape={label.shape} prompt={prompt!r}"
                )


def generate_archive(
    csv_path: Path,
    output_path: Path,
    row_count: int,
    rows_per_category: int,
    feature_dim: int,
    dictionaries: Mapping[str, Mapping[str, np.ndarray]],
    progress_every: int,
) -> None:
    expected_label_dim = feature_dim * 3 + 1 + 4
    if expected_label_dim != 68:
        raise ValueError(
            f"Expected 68 label dimensions but the PKLs imply {expected_label_dim}"
        )

    prompts = np.empty(row_count, dtype=object)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".labels.tmp.npy",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    archive_descriptor, archive_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".archive.tmp.npz",
        dir=output_path.parent,
    )
    os.close(archive_descriptor)
    temporary_archive_path = Path(archive_name)

    try:
        labels = np.lib.format.open_memmap(
            temporary_path,
            mode="w+",
            dtype=np.float64,
            shape=(row_count, expected_label_dim),
        )

        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            validate_csv_header(reader.fieldnames, csv_path)
            rows_written = 0
            for row_index, row in enumerate(reader):
                prompt, label, _ = build_prompt_and_label(
                    row_index,
                    row,
                    rows_per_category,
                    feature_dim,
                    dictionaries,
                )
                prompts[row_index] = prompt
                labels[row_index] = label
                rows_written = row_index + 1
                if progress_every and rows_written % progress_every == 0:
                    print(f"Prepared {rows_written:,}/{row_count:,} rows")

        if rows_written != row_count:
            raise RuntimeError(f"Expected {row_count:,} rows but wrote {rows_written:,}")

        labels.flush()
        np.savez(temporary_archive_path, prompts=prompts, labels=labels)
        # Both paths are in the same directory. Creating a hard link publishes
        # the completed archive atomically and fails if the target already
        # exists, so no concurrent process can be overwritten.
        os.link(temporary_archive_path, output_path)
        print(f"Saved {row_count:,} prompts and labels to {output_path}")
    finally:
        if "labels" in locals():
            labels.flush()
            memory_map = getattr(labels, "_mmap", None)
            if memory_map is not None:
                memory_map.close()
            del labels
        if temporary_path.exists():
            temporary_path.unlink()
        if temporary_archive_path.exists():
            temporary_archive_path.unlink()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else data_dir / DEFAULT_OUTPUT_NAME
    )
    csv_path = data_dir / CSV_NAME

    required_files = [csv_path, *(data_dir / name for name in PKL_FILES.values())]
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Required input files not found: {missing_files}")

    if output_path.exists() and not args.inspect_only:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    row_count = count_csv_rows(csv_path)
    if row_count % 4 != 0:
        raise ValueError(
            f"Expected four equally sized task groups, but CSV row count is {row_count:,}"
        )
    rows_per_category = row_count // 4
    print(f"CSV rows: {row_count:,}; rows per category: {rows_per_category:,}")

    dictionaries, feature_dim = load_normalized_dictionaries(data_dir)
    if args.inspect_only:
        inspect_inputs(
            csv_path,
            row_count,
            rows_per_category,
            feature_dim,
            dictionaries,
        )
        print("Inspection complete; no output file was written.")
        return

    generate_archive(
        csv_path,
        output_path,
        row_count,
        rows_per_category,
        feature_dim,
        dictionaries,
        args.progress_every,
    )


if __name__ == "__main__":
    main()
