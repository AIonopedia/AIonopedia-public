"""Train one final property model on every row of an unsplit prompt CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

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
    release_training_objects,
    resolve_pretrained_checkpoint,
    save_json,
    set_run_seed,
    tokenize_frame,
    validate_common_arguments,
)


PROPERTY_NAMES = (
    "solvation",
    "transfer",
    "density",
    "tension",
    "viscosity",
    "melt",
    "transfer_organic",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a deployment checkpoint on the complete property dataset "
            "after split-based model selection is finished."
        )
    )
    parser.add_argument(
        "--property-name",
        choices=PROPERTY_NAMES,
        required=True,
        help=(
            "Checkpoint name used by agent_demo. Hydration is omitted because "
            "it is derived from solvation and transfer predictions."
        ),
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        required=True,
        help="Original unsplit Prompt,label CSV containing all available rows.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Final checkpoint directory. Defaults to "
            "finetuning_outputs/<property-name>_all."
        ),
    )
    add_model_arguments(parser)
    add_training_arguments(
        parser,
        default_logging_steps=50,
        default_warmup_steps=50,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_common_arguments(args)

    train_path = args.train_csv.expanduser().resolve()
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path("finetuning_outputs") / f"{args.property_name}_all"
    ).expanduser().resolve()
    if is_world_process_zero():
        ensure_output_is_new(output_dir)

    checkpoint_dir = resolve_pretrained_checkpoint(
        args.pretrained_checkpoint,
        args.cache_dir,
    )
    tokenizer = load_tokenizer(args.base_model, args.cache_dir)
    graph_dictionary = load_graph_dictionary(args.graph_dict)

    full_frame = load_prompt_csv(train_path)
    normalizer = LabelNormalizer.from_training_data(full_frame)
    train_dataset = tokenize_frame(
        normalizer.normalize(full_frame),
        tokenizer,
        "Tokenizing complete training data",
    )

    set_run_seed(args.seed)
    model = build_finetuning_model(
        args.base_model,
        checkpoint_dir,
        tokenizer,
        args.cache_dir,
        use_bf16=not args.no_bf16,
    )
    training_args = build_training_arguments(
        args,
        output_dir,
        seed=args.seed,
        has_validation=False,
    )
    trainer = create_trainer(
        model=model,
        training_args=training_args,
        train_dataset=train_dataset,
        validation_dataset=None,
        tokenizer=tokenizer,
        graph_dictionary=graph_dictionary,
        args=args,
    )

    print_once(f"Property: {args.property_name}")
    print_once(f"Complete training CSV: {train_path}")
    print_once(f"Training rows: {len(full_frame):,}")
    print_once(f"Final checkpoint: {output_dir}")
    trainer.train()
    trainer.save_model(output_dir)
    save_json(
        output_dir / "normalization.json",
        {"mean": normalizer.mean, "std": normalizer.std},
    )
    save_json(
        output_dir / "training_metadata.json",
        {
            "property_name": args.property_name,
            "training_rows": len(full_frame),
            "seed": args.seed,
            "source_csv_name": train_path.name,
        },
    )
    print_once(f"Final all-data checkpoint saved to {output_dir}")

    del trainer, model
    release_training_objects()


if __name__ == "__main__":
    main()
