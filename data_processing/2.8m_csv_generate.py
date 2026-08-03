"""Construct a balanced sample of virtual pretraining systems.

This is a reference implementation of the virtual-system construction
procedure used during pretraining. The source molecule collections and the
instantiated pretraining corpus are private and are not distributed.

In the original study, the implicit combinatorial spaces contained roughly
9.85 million possible cation--anion pairs and roughly 1.99 x 10^8 possible
solute--organic-solvent pairs. The pretraining corpus was downsampled from
these much larger spaces without materializing their Cartesian products.

The script creates four equally sized task groups, in this order:

1. solute + organic solvent + temperature;
2. solute + cation + anion + temperature;
3. cation + anion + temperature;
4. cation + anion.

After independently shuffling the four molecule pools, ``itertools.cycle``
provides balanced component coverage. This pairing shortcut represents the
full Cartesian pair space only when the two pool sizes are coprime. If they
are not coprime, the synchronized cycles repeat after their least common
multiple and visit only part of the Cartesian product. This script therefore
requires both cation/anion and solute/organic-solvent pool sizes to be
coprime, and it refuses sample budgets that would repeat a pair.

Generation never overwrites an existing output file. The same input files,
sample count, and seed produce the same CSV.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
from pathlib import Path


DEFAULT_SOURCE_DIR = Path("pretrain")
DEFAULT_OUTPUT = Path("pretrain_newver") / "2.8m_simple.csv"
DEFAULT_SAMPLES_PER_TASK = 700_000
DEFAULT_SEED = 42
TEMPERATURE_MIN_K = 298.0
TEMPERATURE_MAX_K = 398.0
TEMPERATURE_DECIMAL_PLACES = 1

SOURCE_FILES = {
    "cation": "pretrain_cation_smiles.csv",
    "anion": "pretrain_anion_smiles.csv",
    "solute": "pretrain_solute_smiles.csv",
    "organic_solvent": "pretrain_organic_solvent_smiles.csv",
}

OUTPUT_COLUMNS = (
    "Cation_SMILES",
    "Anion_SMILES",
    "Solute_SMILES",
    "Solvent_SMILES",
    "Temperature",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Directory containing the four private one-column SMILES CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV path. Defaults to pretrain_newver/2.8m_simple.csv.",
    )
    parser.add_argument(
        "--samples-per-task",
        type=int,
        default=DEFAULT_SAMPLES_PER_TASK,
        help="Number of rows in each of the four task groups.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed used for component shuffling and temperature generation.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Print progress after this many rows; use 0 to disable.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the inputs and sampling assumptions without writing a CSV.",
    )
    return parser.parse_args()


def load_smiles_csv(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["smiles"]:
            raise ValueError(
                f"Expected exactly one column named 'smiles' in {path}, "
                f"got {reader.fieldnames}"
            )
        smiles_values = [row["smiles"] for row in reader]

    if not smiles_values:
        raise ValueError(f"Expected at least one SMILES row in {path}")
    empty_count = sum(smiles == "" for smiles in smiles_values)
    if empty_count:
        raise ValueError(f"Found {empty_count} empty SMILES values in {path}")
    duplicate_count = len(smiles_values) - len(set(smiles_values))
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate SMILES values in {path}")
    return smiles_values


def load_molecule_pools(source_dir: Path) -> dict[str, list[str]]:
    paths = {role: source_dir / filename for role, filename in SOURCE_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required source files not found: {missing}")
    return {role: load_smiles_csv(path) for role, path in paths.items()}


def require_coprime_pairing(
    first_pool: list[str],
    second_pool: list[str],
    pair_name: str,
) -> int:
    first_size = len(first_pool)
    second_size = len(second_pool)
    greatest_common_divisor = math.gcd(first_size, second_size)
    if greatest_common_divisor != 1:
        raise ValueError(
            f"The {pair_name} pool sizes must be coprime for synchronized "
            "itertools.cycle pairing to traverse the full Cartesian pair space. "
            "Use a different pairing sampler for these inputs."
        )
    return math.lcm(first_size, second_size)


def validate_sampling_configuration(
    pools: dict[str, list[str]],
    samples_per_task: int,
) -> None:
    if samples_per_task <= 0:
        raise ValueError("--samples-per-task must be a positive integer")

    ionic_pair_period = require_coprime_pairing(
        pools["cation"], pools["anion"], "cation/anion"
    )
    solvation_pair_period = require_coprime_pairing(
        pools["solute"], pools["organic_solvent"], "solute/organic-solvent"
    )

    ionic_pair_rows = 3 * samples_per_task
    if ionic_pair_rows > ionic_pair_period:
        raise ValueError(
            "The requested three ionic task groups exceed the unique "
            "cation/anion pairing period and would repeat ion pairs."
        )
    if samples_per_task > solvation_pair_period:
        raise ValueError(
            "The requested solvation task group exceeds the unique "
            "solute/organic-solvent pairing period and would repeat pairs."
        )


def shuffled_copy(values: list[str], random_generator: random.Random) -> list[str]:
    shuffled = values.copy()
    random_generator.shuffle(shuffled)
    return shuffled


def random_temperature(random_generator: random.Random) -> float:
    return round(
        random_generator.uniform(TEMPERATURE_MIN_K, TEMPERATURE_MAX_K),
        TEMPERATURE_DECIMAL_PLACES,
    )


def write_row(
    writer: csv.writer,
    cation: str = "",
    anion: str = "",
    solute: str = "",
    solvent: str = "",
    temperature: float | str = "",
) -> None:
    writer.writerow((cation, anion, solute, solvent, temperature))


def generate_csv(
    pools: dict[str, list[str]],
    output_path: Path,
    samples_per_task: int,
    seed: int,
    progress_every: int,
) -> None:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    random_generator = random.Random(seed)
    cations = shuffled_copy(pools["cation"], random_generator)
    anions = shuffled_copy(pools["anion"], random_generator)
    solutes = shuffled_copy(pools["solute"], random_generator)
    solvents = shuffled_copy(pools["organic_solvent"], random_generator)

    cation_cycle = itertools.cycle(cations)
    anion_cycle = itertools.cycle(anions)
    solute_cycle = itertools.cycle(solutes)
    solvent_cycle = itertools.cycle(solvents)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    created_output = False
    try:
        # Exclusive mode prevents replacement even if the path appears after
        # the initial existence check.
        with output_path.open("x", encoding="utf-8", newline="") as file:
            created_output = True
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(OUTPUT_COLUMNS)

            # Task 1: solute + organic solvent + temperature.
            for _ in range(samples_per_task):
                write_row(
                    writer,
                    solute=next(solute_cycle),
                    solvent=next(solvent_cycle),
                    temperature=random_temperature(random_generator),
                )
                rows_written += 1
                report_progress(rows_written, 4 * samples_per_task, progress_every)

            # Task 2: solute + cation + anion + temperature.
            for _ in range(samples_per_task):
                write_row(
                    writer,
                    cation=next(cation_cycle),
                    anion=next(anion_cycle),
                    solute=next(solute_cycle),
                    temperature=random_temperature(random_generator),
                )
                rows_written += 1
                report_progress(rows_written, 4 * samples_per_task, progress_every)

            # Task 3: cation + anion + temperature.
            for _ in range(samples_per_task):
                write_row(
                    writer,
                    cation=next(cation_cycle),
                    anion=next(anion_cycle),
                    temperature=random_temperature(random_generator),
                )
                rows_written += 1
                report_progress(rows_written, 4 * samples_per_task, progress_every)

            # Task 4: cation + anion.
            for _ in range(samples_per_task):
                write_row(
                    writer,
                    cation=next(cation_cycle),
                    anion=next(anion_cycle),
                )
                rows_written += 1
                report_progress(rows_written, 4 * samples_per_task, progress_every)
    except Exception:
        # Only remove a partial file successfully created by this invocation.
        # If exclusive open failed because another process created the path,
        # that other process's file is left untouched.
        if created_output and output_path.exists():
            output_path.unlink()
        raise

    expected_rows = 4 * samples_per_task
    if rows_written != expected_rows:
        raise RuntimeError(f"Expected {expected_rows:,} rows, wrote {rows_written:,}")
    print(f"Saved {rows_written:,} virtual pretraining samples to {output_path}")


def report_progress(current: int, total: int, progress_every: int) -> None:
    if progress_every and current % progress_every == 0:
        print(f"Generated {current:,}/{total:,} rows")


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if args.progress_every < 0:
        raise ValueError("--progress-every must be zero or a positive integer")

    if not args.validate_only and output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    pools = load_molecule_pools(source_dir)
    validate_sampling_configuration(pools, args.samples_per_task)

    total_rows = 4 * args.samples_per_task
    if args.validate_only:
        print(
            f"Validation passed. This configuration generates {total_rows:,} rows; "
            "no output file was written."
        )
        return

    generate_csv(
        pools,
        output_path,
        args.samples_per_task,
        args.seed,
        args.progress_every,
    )


if __name__ == "__main__":
    main()
