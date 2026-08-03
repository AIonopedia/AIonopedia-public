"""Convert structured experimental CSV files into AIonopedia prompts."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from pathlib import Path

from prompt_schema import PromptType, build_prompt, pattern_temp


REQUIRED_COLUMNS = {
    PromptType.SOLUTE_SOLVENT: ("solute", "temperature", "solvent", "label"),
    PromptType.SOLUTE_IL: ("solute", "temperature", "cation", "anion", "label"),
    PromptType.IL_TEMPERATURE: ("temperature", "cation", "anion", "label"),
    PromptType.IL: ("cation", "anion", "label"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Prompt,label CSV files from one structured CSV or a directory tree. "
            "Existing outputs are never overwritten."
        )
    )
    parser.add_argument("input", type=Path, help="Input CSV file or directory")
    parser.add_argument("output", type=Path, help="Output CSV file or directory")
    parser.add_argument(
        "--prompt-type",
        choices=("auto", *(prompt_type.value for prompt_type in PromptType)),
        default="auto",
        help="Prompt layout; auto detects it independently for each CSV",
    )
    return parser.parse_args()


def detect_prompt_type(fieldnames: list[str]) -> PromptType:
    """Infer the prompt layout from a CSV header."""
    fields = set(fieldnames)
    for prompt_type in (
        PromptType.SOLUTE_SOLVENT,
        PromptType.SOLUTE_IL,
        PromptType.IL_TEMPERATURE,
        PromptType.IL,
    ):
        if set(REQUIRED_COLUMNS[prompt_type]).issubset(fields):
            return prompt_type
    expected = "; ".join(
        f"{prompt_type.value}: {','.join(columns)}"
        for prompt_type, columns in REQUIRED_COLUMNS.items()
    )
    raise ValueError(f"Unable to detect the input schema. Expected one of: {expected}")


def require_cell(row: dict[str, str], column: str, row_number: int) -> str:
    """Return a non-empty, whitespace-free molecular or temperature field."""
    value = (row.get(column) or "").strip()
    if not value:
        raise ValueError(f"Row {row_number}: empty {column!r} value")
    if column != "label" and any(character.isspace() for character in value):
        raise ValueError(f"Row {row_number}: {column!r} must not contain whitespace")
    return value


def validate_number(value: str, column: str, row_number: int) -> None:
    """Reject non-numeric and non-finite temperatures or labels."""
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"Row {row_number}: {column!r} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"Row {row_number}: {column!r} must be finite")


def stage_csv(input_path: Path, output_path: Path, requested_type: str) -> Path:
    """Validate and convert one CSV into a temporary file beside its target."""
    with input_path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"{input_path}: missing CSV header")

        prompt_type = (
            detect_prompt_type(reader.fieldnames)
            if requested_type == "auto"
            else PromptType(requested_type)
        )
        missing = set(REQUIRED_COLUMNS[prompt_type]) - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"{input_path}: missing required columns: {', '.join(sorted(missing))}"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        )
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                writer = csv.DictWriter(temporary, fieldnames=("Prompt", "label"))
                writer.writeheader()
                for row_number, row in enumerate(reader, start=2):
                    values = {
                        column: require_cell(row, column, row_number)
                        for column in REQUIRED_COLUMNS[prompt_type]
                    }
                    validate_number(values["label"], "label", row_number)
                    if "temperature" in values:
                        validate_number(values["temperature"], "temperature", row_number)
                        temperature_text = f"temperature {values['temperature']}K"
                        if pattern_temp.fullmatch(temperature_text) is None:
                            raise ValueError(
                                f"Row {row_number}: temperature must use plain decimal notation"
                            )

                    prompt = build_prompt(
                        prompt_type,
                        solute=values.get("solute"),
                        temperature=values.get("temperature"),
                        cation=values.get("cation"),
                        anion=values.get("anion"),
                        solvent=values.get("solvent"),
                    )
                    writer.writerow({"Prompt": prompt, "label": values["label"]})
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
    return temporary_path


def collect_jobs(input_path: Path, output_path: Path) -> list[tuple[Path, Path]]:
    """Map one input file or directory tree to its output target(s)."""
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() != ".csv":
            raise ValueError("A file input must have a .csv extension")
        if output_path.suffix.lower() != ".csv":
            raise ValueError("A file output must have a .csv extension")
        jobs = [(input_path, output_path)]
    else:
        if output_path == input_path or output_path.is_relative_to(input_path):
            raise ValueError("The output directory must be outside the input directory")
        inputs = sorted(input_path.rglob("*.csv"))
        if not inputs:
            raise ValueError(f"No CSV files found under {input_path}")
        jobs = [(path, output_path / path.relative_to(input_path)) for path in inputs]

    conflicts = [target for _, target in jobs if target.exists()]
    if conflicts:
        raise FileExistsError(f"Refusing to overwrite existing output: {conflicts[0]}")
    return jobs


def main() -> None:
    args = parse_args()
    jobs = collect_jobs(args.input, args.output)
    staged: list[tuple[Path, Path]] = []
    try:
        for input_path, output_path in jobs:
            temporary_path = stage_csv(input_path, output_path, args.prompt_type)
            staged.append((temporary_path, output_path))

        for temporary_path, output_path in staged:
            if output_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
            temporary_path.rename(output_path)
            print(f"Wrote {output_path}")
    except Exception:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
