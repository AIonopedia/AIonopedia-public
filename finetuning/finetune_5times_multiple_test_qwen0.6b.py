"""Repeat special-split fine-tuning and evaluate multiple test CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from finetuning_common import (
    LabelNormalizer,
    add_model_arguments,
    add_training_arguments,
    build_finetuning_model,
    build_training_arguments,
    create_trainer,
    ensure_output_is_new,
    is_world_process_zero,
    load_graph_dictionary,
    load_prompt_csv,
    load_tokenizer,
    print_once,
    regression_metrics,
    release_training_objects,
    resolve_pretrained_checkpoint,
    save_json,
    set_run_seed,
    tokenize_frame,
    validate_common_arguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Repeat fine-tuning on one special-split training CSV and evaluate "
            "every test CSV in a directory."
        )
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Directory whose CSV files are evaluated after every run.",
    )
    parser.add_argument(
        "--validation-csv",
        type=Path,
        default=None,
        help=(
            "Optional monitoring set evaluated once per epoch. It is not used "
            "for checkpoint selection."
        ),
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("finetuning_outputs/repeated_special_split"),
    )
    add_model_arguments(parser)
    add_training_arguments(
        parser,
        default_logging_steps=50,
        default_warmup_steps=50,
    )
    return parser.parse_args()


def collect_test_paths(test_dir: Path, train_path: Path) -> list[Path]:
    test_dir = test_dir.expanduser().resolve()
    if not test_dir.is_dir():
        raise NotADirectoryError(f"Test directory not found: {test_dir}")
    paths = [
        path.resolve()
        for path in sorted(test_dir.glob("*.csv"))
        if path.resolve() != train_path
        and "train" not in path.name.lower()
    ]
    if not paths:
        raise FileNotFoundError(f"No test CSV files found in {test_dir}")
    return paths


def summarize_results(
    results_per_csv: dict[str, list[dict[str, float]]],
) -> dict[str, object]:
    summary = {}
    for filename, runs in results_per_csv.items():
        metric_summary = {}
        for metric_name in (
            "rmse",
            "relative_rmse",
            "kendall_tau",
            "pearson_r",
        ):
            values = np.asarray([run[metric_name] for run in runs], dtype=float)
            metric_summary[metric_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
        summary[filename] = metric_summary
    return {"runs": results_per_csv, "summary": summary}


def main() -> None:
    args = parse_args()
    validate_common_arguments(args)
    if args.runs <= 0:
        raise ValueError("--runs must be positive")

    train_path = args.train_csv.expanduser().resolve()
    test_paths = collect_test_paths(args.test_dir, train_path)
    output_root = args.output_dir.expanduser().resolve()
    if is_world_process_zero():
        ensure_output_is_new(output_root)
    checkpoint_dir = resolve_pretrained_checkpoint(
        args.pretrained_checkpoint,
        args.cache_dir,
    )
    tokenizer = load_tokenizer(args.base_model, args.cache_dir)
    graph_dictionary = load_graph_dictionary(args.graph_dict)

    train_frame = load_prompt_csv(train_path)
    normalizer = LabelNormalizer.from_training_data(train_frame)
    train_dataset = tokenize_frame(
        normalizer.normalize(train_frame),
        tokenizer,
        "Tokenizing training data",
    )

    validation_dataset = None
    if args.validation_csv is not None:
        validation_frame = load_prompt_csv(args.validation_csv)
        validation_dataset = tokenize_frame(
            normalizer.normalize(validation_frame),
            tokenizer,
            "Tokenizing validation data",
        )

    test_datasets = {
        path.name: tokenize_frame(
            normalizer.normalize(load_prompt_csv(path)),
            tokenizer,
            f"Tokenizing {path.name}",
        )
        for path in test_paths
    }
    results_per_csv: dict[str, list[dict[str, float]]] = {
        name: [] for name in test_datasets
    }

    print_once(f"Pretrained checkpoint: {checkpoint_dir}")
    print_once(f"Training data: {train_path}")
    print_once(f"Test files: {', '.join(test_datasets)}")

    for run in range(1, args.runs + 1):
        run_output = output_root / f"run{run}"
        seed = args.seed + run - 1
        set_run_seed(seed)
        print_once(f"\n===== Run {run}/{args.runs}; seed={seed} =====")

        model = build_finetuning_model(
            args.base_model,
            checkpoint_dir,
            tokenizer,
            args.cache_dir,
            use_bf16=not args.no_bf16,
        )
        training_args = build_training_arguments(
            args,
            run_output,
            seed=seed,
            has_validation=validation_dataset is not None,
        )
        trainer = create_trainer(
            model=model,
            training_args=training_args,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            tokenizer=tokenizer,
            graph_dictionary=graph_dictionary,
            args=args,
        )
        trainer.train()
        trainer.save_model(run_output)
        save_json(
            run_output / "normalization.json",
            {"mean": normalizer.mean, "std": normalizer.std},
        )

        for filename, test_dataset in test_datasets.items():
            prediction_output = trainer.predict(test_dataset)
            metrics = regression_metrics(
                prediction_output.label_ids,
                prediction_output.predictions,
                normalizer,
            )
            results_per_csv[filename].append(metrics)
            print_once(
                f"{filename}: RMSE={metrics['rmse']:.6g}, "
                f"relative RMSE={metrics['relative_rmse']:.6g}, "
                f"Kendall tau={metrics['kendall_tau']:.6g}, "
                f"Pearson r={metrics['pearson_r']:.6g}"
            )

        del trainer, model
        release_training_objects()

    results = summarize_results(results_per_csv)
    save_json(output_root / "metrics.json", results)
    if is_world_process_zero():
        print("\n===== Repeated-run summary =====")
        for filename, metric_summary in results["summary"].items():
            print(filename)
            for name, values in metric_summary.items():
                print(f"  {name}: mean={values['mean']:.6g}, std={values['std']:.6g}")
        print(f"Metrics saved to {output_root / 'metrics.json'}")


if __name__ == "__main__":
    main()
