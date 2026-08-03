"""Create leakage-controlled fine-tuning splits from Prompt,label CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

from sklearn.model_selection import GroupKFold

from prompt_schema import ParsedPrompt, parse_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create grouped k-fold splits or hold out one specified ionic liquid."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    kfold = subparsers.add_parser("kfold", help="Create grouped k-fold splits")
    kfold.add_argument("--input", type=Path, required=True, help="Prompt,label CSV")
    kfold.add_argument("--output-dir", type=Path, required=True)
    kfold.add_argument("--folds", type=int, default=5)
    kfold.add_argument(
        "--group-by",
        choices=("cation", "cation-anion", "ternary"),
        required=True,
        help=(
            "Leakage-control unit. For solute-solvent prompts, cation means solvent "
            "and cation-anion means solute-solvent."
        ),
    )
    kfold.add_argument("--seed", type=int, default=42)

    special = subparsers.add_parser(
        "special", help="Hold out every row containing one exact cation-anion pair"
    )
    special.add_argument("--input", type=Path, required=True, help="Prompt,label CSV")
    special.add_argument("--output-dir", type=Path, required=True)
    special.add_argument("--cation", required=True, help="Exact cation SMILES in the CSV")
    special.add_argument("--anion", required=True, help="Exact anion SMILES in the CSV")
    return parser.parse_args()


def validate_label(value: str | None, row_number: int) -> None:
    """Require a finite numeric regression label."""
    try:
        number = float(value) if value is not None else math.nan
    except ValueError as exc:
        raise ValueError(f"Row {row_number}: label must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"Row {row_number}: label must be finite")


def read_dataset(input_path: Path) -> tuple[list[str], list[dict[str, str]], list[ParsedPrompt]]:
    """Read and validate a fine-tuning CSV."""
    input_path = input_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError("Input CSV is missing a header")
        missing = {"Prompt", "label"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        rows: list[dict[str, str]] = []
        parsed_prompts: list[ParsedPrompt] = []
        for row_number, row in enumerate(reader, start=2):
            prompt = row.get("Prompt")
            if prompt is None or not prompt.strip():
                raise ValueError(f"Row {row_number}: Prompt must not be empty")
            validate_label(row.get("label"), row_number)
            try:
                parsed = parse_prompt(prompt)
            except ValueError as exc:
                raise ValueError(f"Row {row_number}: {exc}") from exc
            rows.append(row)
            parsed_prompts.append(parsed)

    if not rows:
        raise ValueError("Input CSV contains no data rows")
    return list(reader.fieldnames), rows, parsed_prompts


def dataset_name(input_path: Path) -> str:
    """Derive concise historical-style output names."""
    return input_path.stem.removesuffix("_all")


def preflight_outputs(paths: list[Path], input_path: Path) -> None:
    """Reject collisions before writing any split."""
    input_resolved = input_path.expanduser().resolve()
    for path in paths:
        if path.expanduser().resolve() == input_resolved:
            raise ValueError("An output path resolves to the input CSV")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")


def stage_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    """Write rows to a temporary file beside the final target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            writer = csv.DictWriter(temporary, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def commit_outputs(
    outputs: list[tuple[Path, list[dict[str, str]]]],
    fieldnames: list[str],
    input_path: Path,
) -> None:
    """Stage every output and publish them only after all writes succeed."""
    final_paths = [path for path, _ in outputs]
    preflight_outputs(final_paths, input_path)
    staged: list[tuple[Path, Path]] = []
    try:
        for final_path, rows in outputs:
            staged.append((stage_rows(final_path, fieldnames, rows), final_path))
        for temporary_path, final_path in staged:
            if final_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing output: {final_path}")
            temporary_path.rename(final_path)
            print(f"Wrote {final_path}")
    except Exception:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)
        raise


def run_kfold(args: argparse.Namespace) -> None:
    """Create grouped folds with no group overlap between train and test."""
    fieldnames, rows, parsed_prompts = read_dataset(args.input)
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")

    group_components = [
        parsed.group_components(args.group_by) for parsed in parsed_prompts
    ]
    groups = [
        json.dumps(components, ensure_ascii=False, separators=(",", ":"))
        for components in group_components
    ]
    if len(set(groups)) < args.folds:
        raise ValueError("The number of unique groups is smaller than --folds")

    splitter = GroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    name = dataset_name(args.input)
    output_dir = args.output_dir.expanduser().resolve()
    outputs: list[tuple[Path, list[dict[str, str]]]] = []

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(rows, groups=groups), start=1
    ):
        train_groups = {groups[index] for index in train_indices}
        test_groups = {groups[index] for index in test_indices}
        if train_groups & test_groups:
            raise AssertionError(f"Fold {fold} contains train/test group leakage")

        fold_dir = output_dir / f"fold{fold}"
        outputs.extend(
            [
                (
                    fold_dir / f"train_{name}_fold_{fold}.csv",
                    [rows[index] for index in train_indices],
                ),
                (
                    fold_dir / f"test_{name}_fold_{fold}.csv",
                    [rows[index] for index in test_indices],
                ),
            ]
        )

    commit_outputs(outputs, fieldnames, args.input)


def run_special(args: argparse.Namespace) -> None:
    """Hold out all temperatures and solutes for one exact ionic-liquid pair."""
    fieldnames, rows, parsed_prompts = read_dataset(args.input)
    cation = args.cation.strip()
    anion = args.anion.strip()
    if not cation or not anion:
        raise ValueError("--cation and --anion must not be empty")

    test_indices: list[int] = []
    train_indices: list[int] = []
    for index, parsed in enumerate(parsed_prompts):
        if parsed.cation is None or parsed.anion is None:
            raise ValueError("special split only supports ionic-liquid prompts")
        if parsed.cation == cation and parsed.anion == anion:
            test_indices.append(index)
        else:
            train_indices.append(index)

    if not test_indices:
        raise ValueError("The specified cation-anion pair was not found in the input CSV")
    if not train_indices:
        raise ValueError("The specified pair would leave an empty training split")

    name = dataset_name(args.input)
    output_dir = args.output_dir.expanduser().resolve()
    outputs = [
        (output_dir / f"train_{name}.csv", [rows[index] for index in train_indices]),
        (output_dir / f"test_{name}.csv", [rows[index] for index in test_indices]),
    ]
    commit_outputs(outputs, fieldnames, args.input)


def main() -> None:
    args = parse_args()
    if args.command == "kfold":
        run_kfold(args)
    else:
        run_special(args)


if __name__ == "__main__":
    main()
