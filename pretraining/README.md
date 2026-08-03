# Pretraining

This directory contains the reference script used to pretrain the AIonopedia
multimodal model. The private training corpus and molecular-graph dictionary
are not distributed. The pretrained weights corresponding to this code are
available from
[`chitanda-eru/AIonopedia`](https://huggingface.co/chitanda-eru/AIonopedia) on
Hugging Face.

The complete model architecture is grouped in [`modeling`](../modeling/README.md).
Shared graph/language components are defined in `modeling/multimodal.py`, while
`modeling/pretraining.py` defines the pretraining `MultiModalLLM`, including its
momentum encoders, queues, auxiliary heads, and forward pass. This script focuses on
data loading, loss composition, optimization, and distributed training.

The historical filename `pretrain_without_property_qwen0.6b.py` distinguishes
this stage from fine-tuning on experimentally measured target properties. It
does not mean that molecular-property descriptors are absent: those
descriptors are used as self-supervised pretraining targets.

The archived training log and automatically generated PEFT model card date
from June 24, 2025. Local filesystem timestamps may instead reflect when those
artifacts were later downloaded or copied.

## Inputs

The script consumes two private artifacts produced by the
[`data_processing`](../data_processing/README.md) pipeline:

```text
pretrain_newver/
|-- simple_prompts_and_labels_2.8m_68dim_norm_qwen.npz
`-- smiles_to_graph_new_fixed.pkl
```

The NPZ contains Qwen-style prompts and 68-dimensional targets. The graph PKL
maps every SMILES in the instantiated corpus to the checkpoint-compatible
molecular graph representation. Neither file is included in the public
repository.

The label rows contain 68 supervised values: 64 continuous-property targets
followed by a four-value one-hot task indicator. For exact compatibility with
the released training run, the model head has 71 outputs: 64 regression logits
followed by seven classification logits. Classification targets therefore use
indices 0-3 only. The remaining three logits have no corresponding positive
class in the labels, but they still participate as negative classes in the
seven-class cross-entropy denominator.

This historical 71-output layout is retained to reproduce the released
pretraining objective. The pretraining head is not transferred to downstream
fine-tuning, which initializes a new one-dimensional regression head.

## Software requirements

For the closest reproduction of the released training setup, create and
activate the repository-level `environment-pretraining.yml`. It records the
Python 3.12.9 and CUDA 12.4 environment used for the released run:

```bash
conda env create --file environment-pretraining.yml
conda activate aionopedia-pretraining
```

The same environment is used by `data_processing/`.

Its core training packages are:

- Python 3.12.9;
- PyTorch 2.6.0 with CUDA 12.4;
- Transformers 4.52.4 (the released training configuration; 4.53.2 is also
  compatible);
- PEFT 0.14.0;
- Datasets, NumPy, pandas, and PyTorch Geometric.

The Qwen3 requirement is documented on the
[Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B). Select the
PyTorch build appropriate for the CUDA version installed on the training
system. Transformers releases earlier than 4.51.0 cannot load Qwen3.

The historical training run instantiated the generic `PeftModel` by leaving
the LoRA `task_type` unset. The released adapter configuration retains that
setting; downstream code therefore loads it through the generic `PeftModel`.

## Distributed training

Run the command from the repository root. The released model was trained on a
single node with eight GPUs, using one training process per GPU:

```bash
torchrun --nproc_per_node=8 \
  pretraining/pretrain_without_property_qwen0.6b.py
```

The defaults use:

```text
base model:  Qwen/Qwen3-0.6B
data:        pretrain_newver/
output:      pretraining_outputs/AIonopedia/
```

Paths can be overridden without editing the script:

```bash
torchrun --nproc_per_node=8 \
  pretraining/pretrain_without_property_qwen0.6b.py \
  --base-model Qwen/Qwen3-0.6B \
  --data-dir /path/to/private_pretraining_data \
  --output-dir /path/to/pretraining_output
```

`torchrun` supplies the distributed rank through the process environment, and
the Transformers `Trainer` initializes distributed data parallel training.
Only rank zero writes checkpoints, preventing concurrent writes to the same
files.

The script refuses to start if `--output-dir` already exists and is nonempty.
Use a new directory for a new run; this reference entry point does not resume or
overwrite an earlier training run.

## Released training configuration

| Setting | Value |
| --- | --- |
| Number of processes | 8 |
| Per-device batch size | 32 |
| Gradient accumulation | 2 steps |
| Effective global batch size | 512 |
| Epochs | 5 |
| Learning rate | `2e-4` |
| LoRA learning rate | `1e-4` |
| Weight decay | `0.01` |
| Warmup | 1,000 steps |
| Scheduler | Cosine |
| Precision | bfloat16 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.1 |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Monitoring subset | 70,000 training examples |

The defaults in the script reproduce this configuration. Arguments such as
`--batch-size`, `--epochs`, and `--learning-rate` are exposed for experiments,
but changing them no longer corresponds to the released checkpoint.
Because graph-text matching uses in-batch negative samples, the per-device batch
size must be at least two.

## Loss monitoring

The `valid` split is intentionally a subset sampled from the pretraining
corpus. It is not a held-out validation set and must not be interpreted as a
generalization estimate. It is used to monitor the approximate loss trajectory
once per epoch; it is not used for best-checkpoint selection.

The historical run did not fix the random state used to select this monitoring
subset. The default therefore leaves `--monitor-seed` unset. A seed can be
provided when deterministic monitoring rows are useful for a new run.

For exact checkpoint reproduction, the historical forward path is retained:
monitoring forwards also update the non-gradient momentum encoders and
contrastive queues. They do not update ordinary model parameters through
backpropagation, but their momentum-state updates are carried into subsequent
training. Adding an evaluation-only guard would therefore change the training
trajectory.

## Training objectives

The total objective combines:

- regression over the first 64 continuous targets;
- classification of the four-dimensional task indicator using the historical
  seven-logit classification head;
- graph-text matching with in-batch negative sampling;
- momentum graph-text contrastive alignment; and
- graph-conditioned next-token prediction.

The loss weights are retained exactly in the training script.

## Output layout

After training, the final output directory contains the same downstream
checkpoint layout as the Hugging Face release:

```text
pretraining_outputs/AIonopedia/
|-- adapter_config.json
|-- adapter_model.safetensors
|-- GNN_state_dict.pt
|-- projector_llm_state_dict.pt
|-- projector_gnn_state_dict.pt
|-- projector_temp_state_dict.pt
|-- embedding_property_state_dict.pt
|-- graph_merge_encoder_state_dict.pt
|-- fc_out_state_dict.pt
|-- decoder1_state_dict.pt
|-- decoder2_state_dict.pt
`-- segment_embeddings.pt
```

Epoch checkpoint directories and Trainer state files are also created during
training. The modular files above initialize downstream fine-tuning. The
momentum encoders, contrastive queues, and heads used only by pretraining
objectives are intentionally not part of the released downstream checkpoint.

`pretraining_outputs/` is excluded by the repository `.gitignore`; publish
weights through the dedicated model repository rather than committing them to
GitHub.
