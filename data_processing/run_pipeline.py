"""Run the private-data preprocessing stages in dependency order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent

DEFAULT_SOURCE_DIR = Path("pretrain")
DEFAULT_WORK_DIR = Path("pretrain_newver")
DEFAULT_SAMPLES_PER_TASK = 700_000
DEFAULT_SEED = 42

PROPERTY_FILES = (
    "new_pretrain_cation_tensor.pkl",
    "new_pretrain_anion_tensor.pkl",
    "new_pretrain_solute_tensor.pkl",
    "new_pretrain_organic_solvent_tensor.pkl",
)
GRAPH_FILE = "smiles_to_graph_new_fixed.pkl"
SAMPLE_FILE = "2.8m_simple.csv"
ARCHIVE_FILE = "simple_prompts_and_labels_2.8m_68dim_norm_qwen.npz"

STEP_ORDER = (
    "property_tensors",
    "molecular_graphs",
    "virtual_samples",
    "training_archive",
)


@dataclass(frozen=True)
class PipelineStep:
    name: str
    description: str
    command: tuple[str, ...]
    outputs: tuple[Path, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Directory containing the four private one-column SMILES CSV files.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Directory for all generated private intermediate artifacts.",
    )
    parser.add_argument(
        "--samples-per-task",
        type=int,
        default=DEFAULT_SAMPLES_PER_TASK,
        help="Number of rows generated for each of the four virtual tasks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed passed to virtual-system sampling.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Progress interval for the CSV and NPZ stages; use 0 to disable.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable all progress bars and periodic progress messages.",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=STEP_ORDER,
        default=None,
        help="Run only the selected stages, still in dependency order.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print the commands in execution order without running them.",
    )
    return parser.parse_args()


def build_steps(
    source_dir: Path,
    work_dir: Path,
    samples_per_task: int,
    seed: int,
    progress_every: int,
    no_progress: bool,
) -> tuple[PipelineStep, ...]:
    python = sys.executable
    property_outputs = tuple(work_dir / name for name in PROPERTY_FILES)
    graph_output = work_dir / GRAPH_FILE
    sample_output = work_dir / SAMPLE_FILE
    archive_output = work_dir / ARCHIVE_FILE

    property_command = [
        python,
        str(SCRIPT_DIR / "property_tensor_generate.py"),
        "--source-dir",
        str(source_dir),
        "--output-dir",
        str(work_dir),
    ]
    graph_command = [
        python,
        str(SCRIPT_DIR / "smiles_to_graph_generate.py"),
        "--source-dir",
        str(source_dir),
        "--output",
        str(graph_output),
    ]
    sample_command = [
        python,
        str(SCRIPT_DIR / "2.8m_csv_generate.py"),
        "--source-dir",
        str(source_dir),
        "--output",
        str(sample_output),
        "--samples-per-task",
        str(samples_per_task),
        "--seed",
        str(seed),
        "--progress-every",
        "0" if no_progress else str(progress_every),
    ]
    archive_command = [
        python,
        str(SCRIPT_DIR / "synthesize_data.py"),
        "--data-dir",
        str(work_dir),
        "--output",
        str(archive_output),
        "--progress-every",
        "0" if no_progress else str(progress_every),
    ]

    if no_progress:
        property_command.append("--no-progress")
        graph_command.append("--no-progress")

    return (
        PipelineStep(
            "property_tensors",
            "compute 21-dimensional molecular property tensors",
            tuple(property_command),
            property_outputs,
        ),
        PipelineStep(
            "molecular_graphs",
            "construct checkpoint-compatible molecular graphs",
            tuple(graph_command),
            (graph_output,),
        ),
        PipelineStep(
            "virtual_samples",
            "sample the four virtual pretraining tasks",
            tuple(sample_command),
            (sample_output,),
        ),
        PipelineStep(
            "training_archive",
            "assemble normalized Qwen prompts and 68-dimensional labels",
            tuple(archive_command),
            (archive_output,),
        ),
    )


def selected_steps(
    steps: tuple[PipelineStep, ...],
    requested: list[str] | None,
) -> tuple[PipelineStep, ...]:
    if requested is None:
        return steps
    requested_set = set(requested)
    return tuple(step for step in steps if step.name in requested_set)


def ensure_no_selected_output_exists(steps: tuple[PipelineStep, ...]) -> None:
    existing = [path for step in steps for path in step.outputs if path.exists()]
    if existing:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Refusing to start because selected outputs already exist:\n"
            f"{formatted}\nSelect only unfinished stages with --steps or use a new work directory."
        )


def ensure_archive_dependencies(
    steps: tuple[PipelineStep, ...],
    work_dir: Path,
) -> None:
    selected_names = {step.name for step in steps}
    if "training_archive" not in selected_names:
        return

    requirements: list[tuple[Path, str]] = [
        *((work_dir / name, "property_tensors") for name in PROPERTY_FILES),
        (work_dir / SAMPLE_FILE, "virtual_samples"),
    ]
    missing = [
        path
        for path, producing_step in requirements
        if not path.is_file() and producing_step not in selected_names
    ]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "The training_archive stage requires missing upstream artifacts:\n"
            f"{formatted}\nInclude their producing stages or provide the existing files."
        )


def display_plan(steps: tuple[PipelineStep, ...]) -> None:
    print("Execution plan:")
    for index, step in enumerate(steps, start=1):
        print(f"{index}. {step.name}: {step.description}")
        print(f"   {subprocess.list2cmdline(step.command)}")


def run_steps(steps: tuple[PipelineStep, ...]) -> None:
    for index, step in enumerate(steps, start=1):
        print(f"\n[{index}/{len(steps)}] {step.name}: {step.description}", flush=True)
        subprocess.run(step.command, cwd=REPOSITORY_ROOT, check=True)
    print("\nSelected data-processing stages completed successfully.")


def main() -> None:
    args = parse_args()
    if args.samples_per_task <= 0:
        raise ValueError("--samples-per-task must be a positive integer")
    if args.progress_every < 0:
        raise ValueError("--progress-every must be zero or a positive integer")

    source_dir = args.source_dir.expanduser().resolve()
    work_dir = args.work_dir.expanduser().resolve()
    all_steps = build_steps(
        source_dir,
        work_dir,
        args.samples_per_task,
        args.seed,
        args.progress_every,
        args.no_progress,
    )
    steps = selected_steps(all_steps, args.steps)
    display_plan(steps)

    if args.plan_only:
        print("Plan only; no commands were run and no files were written.")
        return

    ensure_no_selected_output_exists(steps)
    ensure_archive_dependencies(steps, work_dir)
    run_steps(steps)


if __name__ == "__main__":
    main()
