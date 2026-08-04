"""Pretrain the AIonopedia multimodal model on virtual molecular systems.

The historical name ``without_property`` distinguishes this stage from
fine-tuning on experimentally measured target properties. Pretraining still
uses molecular-property descriptors as self-supervised targets.
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
from functools import partial
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import peft
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from modeling.pretraining import MultiModalLLM  # noqa: E402

DEFAULT_DATA_DIR = Path("pretrain_newver")
DEFAULT_OUTPUT_DIR = Path("pretraining_outputs/AIonopedia")
DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
ARCHIVE_FILENAME = "simple_prompts_and_labels_2.8m_68dim_norm_qwen.npz"
GRAPH_FILENAME = "smiles_to_graph_new_fixed.pkl"

pattern_solute = re.compile(r"solute\s+(\S+)")
pattern_cation = re.compile(r"cation\s+(\S+)")
pattern_anion = re.compile(r"anion\s+(\S+)")
pattern_solvent = re.compile(r"solvent\s+(\S+)")
pattern_temp = re.compile(r"temperature\s+([\d.]+)K")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the private prompt/label NPZ and graph PKL.",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="Hugging Face model ID or local directory for the Qwen3-0.6B base model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for checkpoints and final pretrained weights.",
    )
    parser.add_argument(
        "--monitor-size",
        type=int,
        default=70_000,
        help="Number of training examples reused for approximate loss monitoring.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Per-device batch size.")
    parser.add_argument("--epochs", type=float, default=5, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42, help="Trainer random seed.")
    parser.add_argument("--data-seed", type=int, default=1, help="Training sampler seed.")
    parser.add_argument(
        "--monitor-seed",
        type=int,
        default=None,
        help="Optional seed for the monitoring subset; omitted in the historical run.",
    )
    parser.add_argument(
        "--no-bf16",
        action="store_true",
        help="Disable bfloat16 training (the released checkpoint was trained with bfloat16).",
    )
    parser.add_argument(
        "--local-rank",
        "--local_rank",
        type=int,
        default=-1,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()

def load_npz_as_dataframe(npz_file: Path) -> pd.DataFrame:
    """Load the generated prompt/label archive into the historical table layout."""
    with np.load(npz_file, allow_pickle=True) as data:
        prompts = data["prompts"]
        labels = data["labels"]

    if prompts.ndim != 1:
        raise ValueError(f"Expected prompts with shape (N,), got {prompts.shape}.")
    if len(prompts) != len(labels):
        raise ValueError("The prompt and label arrays must contain the same number of rows.")
    if labels.ndim != 2 or labels.shape[1] != 68:
        raise ValueError(f"Expected labels with shape (N, 68), got {labels.shape}.")

    return pd.DataFrame(
        {
            "Prompt": prompts,
            "label": [label.flatten() for label in labels],
        }
    )


def smiles_to_graph(smiles, graph_dict):
    return graph_dict[smiles]


def empty_graph():
    return Data(
        x=torch.empty(0, 35),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_attr=torch.empty(0, 11),
    )


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        num_params = param.numel()
        # Account for parameters initialized under DeepSpeed ZeRO-3.
        if num_params == 0 and hasattr(param, "ds_numel"):
            num_params = param.ds_numel

        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )

def process_examples(examples, tokenizer):
    prompts = examples["Prompt"]

    solute_smiles_list = []
    cation_smiles_list = []
    anion_smiles_list = []

    temps = []
    property_list = []

    for prompt in prompts:

        cation_match = pattern_cation.search(prompt)
        anion_match = pattern_anion.search(prompt)
        solvent_match = pattern_solvent.search(prompt)
        solute_match = pattern_solute.search(prompt)
        temp_match = pattern_temp.search(prompt)

        if cation_match:
            cation_smile = cation_match.group(1).strip()
            cation_smiles_list.append(cation_smile)
        else:
            solvent_smile = solvent_match.group(1).strip()
            cation_smiles_list.append(solvent_smile)

        if anion_match:
            anion_smile = anion_match.group(1).strip()
            anion_smiles_list.append(anion_smile)
        else:
            anion_smiles_list.append("")

        if solute_match:
            solute_smile = solute_match.group(1).strip()
            solute_smiles_list.append(solute_smile)
        else:
            solute_smiles_list.append("")

        if temp_match:
            temp_value = float(temp_match.group(1).strip()) / 1000.0
            temps.append(temp_value)
        else:
            temps.append(0.0)

        if solvent_match and not cation_match and not anion_match and solute_match and temp_match:
            property_list.append(0)
        elif not solvent_match and cation_match and anion_match and solute_match and temp_match:
            property_list.append(1)
        elif not solvent_match and cation_match and anion_match and not solute_match and temp_match:
            property_list.append(2)
        elif not solvent_match and cation_match and anion_match and not solute_match and not temp_match:
            property_list.append(3)
        else:
            raise ValueError(f"Prompt does not match a supported pretraining task: {prompt}")

    # Preserve the historical untruncated prompt tokenization.
    tokenized = tokenizer(prompts, padding=True, truncation=False)

    tokenized["solute_smiles"] = solute_smiles_list
    tokenized["cation_smiles"] = cation_smiles_list
    tokenized["anion_smiles"] = anion_smiles_list
    tokenized["property"] = property_list
    tokenized["temp"] = temps

    tokenized["reg_labels"] = examples["label"]
    return tokenized

def collate_fn(examples, tokenizer, graph_dict):
    solute_graphs = []
    cation_graphs = []
    anion_graphs = []
    temps = []
    properties = []

    input_ids = []
    attention_masks = []

    for ex in examples:

        cation_smiles = ex["cation_smiles"]
        cation_g = smiles_to_graph(cation_smiles, graph_dict)
        cation_graphs.append(cation_g)

        anion_smiles = ex["anion_smiles"]
        if anion_smiles != "":
            anion_g = smiles_to_graph(anion_smiles, graph_dict)
        else:
            anion_g = empty_graph()
        anion_graphs.append(anion_g)

        solute_smiles = ex["solute_smiles"]
        if solute_smiles != "":
            solute_g = smiles_to_graph(solute_smiles, graph_dict)
        else:
            solute_g = empty_graph()
        solute_graphs.append(solute_g)

        temps.append(ex["temp"])

        properties.append(ex["property"])

        input_ids.append(ex["input_ids"])
        attention_masks.append(ex["attention_mask"])

    # Batch the three graph roles independently.
    batched_solute_graph = Batch.from_data_list(solute_graphs)
    batched_cation_graph = Batch.from_data_list(cation_graphs)
    batched_anion_graph = Batch.from_data_list(anion_graphs)

    temps = torch.tensor(temps, dtype=torch.float32)
    properties = torch.tensor(properties, dtype=torch.long)

    text_batch = {"input_ids": input_ids, "attention_mask": attention_masks}
    text_batch = tokenizer.pad(text_batch, padding="longest", return_tensors="pt")

    text_batch["solute_graph"] = batched_solute_graph
    text_batch["cation_graph"] = batched_cation_graph
    text_batch["anion_graph"] = batched_anion_graph
    text_batch["temp"] = temps.unsqueeze(-1)
    text_batch["property"] = properties

    reg_labels = [example["reg_labels"] for example in examples]
    reg_label_matrix = np.asarray(reg_labels)
    text_batch["reg_labels"] = torch.as_tensor(
        reg_label_matrix,
        dtype=torch.float32,
    )

    return text_batch


def build_training_args(args: argparse.Namespace) -> TrainingArguments:
    output_dir = args.output_dir.expanduser().resolve()

    # Reproducibility note: GTM relies on in-batch negative sampling and therefore
    # assumes that each forward batch contains at least two examples. A
    # general-purpose training entry point would enforce this condition explicitly
    # or drop singleton tail batches. The released dataset and batch configuration
    # satisfy this assumption, so the original data-loader behavior is retained.
    return TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        seed=args.seed,
        data_seed=args.data_seed,
        weight_decay=0.01,
        logging_dir=str(output_dir / "logs"),
        logging_steps=args.logging_steps,
        load_best_model_at_end=False,
        metric_for_best_model="loss",
        bf16=not args.no_bf16,
        lr_scheduler_type="cosine",
        max_grad_norm=2,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_total_limit=args.save_total_limit,
        remove_unused_columns=False,
        resume_from_checkpoint=False,
    )


def ensure_output_is_new(path: Path) -> None:
    """Refuse to mix a new run with an existing pretraining output."""
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to reuse a nonempty output path: {path}")


class CustomTrainer(Trainer):
    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        param_optimizer = list(self.model.named_parameters())

        lora_params = [
            param for name, param in param_optimizer if "lora" in name.lower()
        ]
        other_params = [
            param for name, param in param_optimizer if "lora" not in name.lower()
        ]

        optimizer_grouped_parameters = [
            {"params": other_params, "lr": self.args.learning_rate},
            {"params": lora_params, "lr": self.args.learning_rate * 0.5},
        ]

        self.optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.args.learning_rate,
        )
        return self.optimizer

    def save_model(self, output_dir=None, _internal_call=False):
        # Under torchrun, only the designated saving process may write files.
        if not self.args.should_save:
            return
        if output_dir is None:
            output_dir = self.args.output_dir

        os.makedirs(output_dir, exist_ok=True)

        # Keep the modular layout used by the released Hugging Face checkpoint.
        if hasattr(self.model.llm, "save_pretrained"):
            self.model.llm.save_pretrained(output_dir)
        else:
            super().save_model(output_dir, _internal_call)
        state_dict_files = {
            "GNN_state_dict.pt": self.model.GNN,
            "projector_llm_state_dict.pt": self.model.projector_llm,
            "projector_gnn_state_dict.pt": self.model.projector_gnn,
            "projector_temp_state_dict.pt": self.model.projector_temp,
            "embedding_property_state_dict.pt": self.model.embedding_property,
            "graph_merge_encoder_state_dict.pt": self.model.graph_merge_encoder,
            "fc_out_state_dict.pt": self.model.fc_out,
            "decoder1_state_dict.pt": self.model.decoder1,
            "decoder2_state_dict.pt": self.model.decoder2,
        }
        for filename, module in state_dict_files.items():
            torch.save(module.state_dict(), os.path.join(output_dir, filename))

        # Save the learned segment embeddings in the historical file layout.
        segment_embed_dict = {
            "segment_embed_temp": self.model.segment_embed_temp,
            "segment_embed_solute": self.model.segment_embed_solute,
            "segment_embed_cation": self.model.segment_embed_cation,
            "segment_embed_anion": self.model.segment_embed_anion,
            "segment_embed_property": self.model.segment_embed_property,
        }
        torch.save(segment_embed_dict, os.path.join(output_dir, "segment_embeddings.pt"))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Combine regression, task classification, alignment, and LM losses."""
        reg_labels = inputs.pop("reg_labels")
        outputs = model(**inputs)
        regression_logits = outputs["regression_logits"]

        # Labels have 64 continuous values and four one-hot values, while
        # regression_logits[:, 64:] contains the historical seven class logits.
        reg_logits_reg = regression_logits[:, :64]
        reg_logits_cls = regression_logits[:, 64:]
        reg_labels_reg = reg_labels[:, :64]
        reg_labels_cls = reg_labels[:, 64:]

        regression_loss = F.mse_loss(reg_logits_reg, reg_labels_reg, reduction="mean")

        cls_targets = torch.argmax(reg_labels_cls, dim=1)
        classification_loss = F.cross_entropy(reg_logits_cls, cls_targets)

        momentum_loss = outputs["momentum_loss"]

        gtm_labels = outputs["gtm_labels"]
        gtm_logits = outputs["gtm_logits"]
        loss_gtm = F.cross_entropy(gtm_logits, gtm_labels)
        gtg_loss = outputs["gtg_loss"]

        total_loss = (
            2 * loss_gtm
            + regression_loss
            + 0.2 * momentum_loss
            + 0.5 * classification_loss
            + 0.2 * gtg_loss
        )

        return (total_loss, outputs) if return_outputs else total_loss

def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    archive_path = data_dir / ARCHIVE_FILENAME
    graph_path = data_dir / GRAPH_FILENAME

    if args.monitor_size <= 0:
        raise ValueError("--monitor-size must be a positive integer.")
    if args.batch_size < 2:
        raise ValueError(
            "--batch-size must be at least 2 because in-batch negative sampling "
            "cannot operate on a singleton batch."
        )
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient-accumulation-steps must be a positive integer.")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps cannot be negative.")
    if args.logging_steps <= 0:
        raise ValueError("--logging-steps must be a positive integer.")
    if args.save_total_limit <= 0:
        raise ValueError("--save-total-limit must be a positive integer.")
    if int(os.environ.get("RANK", "0")) == 0:
        ensure_output_is_new(output_dir)
    for input_path in (archive_path, graph_path):
        if not input_path.is_file():
            raise FileNotFoundError(f"Required pretraining input not found: {input_path}")

    pretrain_data = load_npz_as_dataframe(archive_path)
    if args.monitor_size > len(pretrain_data):
        raise ValueError(
            f"--monitor-size ({args.monitor_size}) exceeds the corpus size "
            f"({len(pretrain_data)})."
        )

    # This subset intentionally overlaps the training corpus. It is used only
    # to monitor the approximate loss trajectory, not to estimate held-out
    # generalization. Leaving monitor_seed unset reproduces the historical run.
    monitor_data = pretrain_data.sample(
        frac=1,
        random_state=args.monitor_seed,
    ).reset_index(drop=True).iloc[: args.monitor_size]
    dataset_dict = datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_pandas(pretrain_data),
            "valid": datasets.Dataset.from_pandas(monitor_data),
        }
    )

    with graph_path.open("rb") as handle:
        graph_dict = pickle.load(handle)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="right")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if not args.no_bf16 else torch.float32,
        pad_token_id=tokenizer.pad_token_id,
    )
    if base_model.config.hidden_size != 1024:
        raise ValueError(
            "This checkpoint architecture requires a base model hidden size of 1024; "
            f"got {base_model.config.hidden_size}."
        )

    peft_config = peft.LoraConfig(
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    lora_model = peft.get_peft_model(base_model, peft_config)
    model = MultiModalLLM(lora_model, llm_dim=1024)
    for name, parameter in model.llm.named_parameters():
        parameter.requires_grad = "lora" in name.lower()

    if int(os.environ.get("RANK", "0")) == 0:
        print_trainable_parameters(model)
        print(model)

    tokenized_datasets = dataset_dict.map(
        partial(process_examples, tokenizer=tokenizer),
        batched=True,
    )
    tokenized_datasets["train"] = tokenized_datasets["train"].remove_columns(
        ["Prompt", "label"]
    )
    tokenized_datasets["valid"] = tokenized_datasets["valid"].remove_columns(
        ["Prompt", "label"]
    )

    training_args = build_training_args(args)
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["valid"],
        tokenizer=tokenizer,
        data_collator=partial(
            collate_fn,
            tokenizer=tokenizer,
            graph_dict=graph_dict,
        ),
    )

    trainer.train()
    eval_results = trainer.evaluate()
    if trainer.is_world_process_zero():
        print(f"Evaluation results: {eval_results}")

    trainer.save_model(training_args.output_dir)
    if trainer.is_world_process_zero():
        print(f"Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    main()
