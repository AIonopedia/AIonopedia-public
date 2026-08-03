# AIonopedia

AIonopedia is a large-language-model-orchestrated agentic framework for
ionic-liquid (IL) research and discovery, built around a domain-specific
multimodal foundation model. It integrates information retrieval, chemical
reasoning, property prediction, and autonomous tool execution within a unified
architecture. This repository contains the public data-processing,
pretraining, fine-tuning, model-definition, and Agent reference code.

The private datasets and property-specific fine-tuned checkpoints used in the
study are not distributed. The released pretrained checkpoint is available on
[Hugging Face](https://huggingface.co/chitanda-eru/AIonopedia).

## Release scope

| Artifact | Availability |
| --- | --- |
| Data-processing code and input schemas | Included |
| Pretraining code and model architecture | Included |
| Pretrained AIonopedia checkpoint | [Hugging Face](https://huggingface.co/chitanda-eru/AIonopedia) |
| Private pretraining corpus and graph dictionary | Not distributed |
| Fine-tuning and split-generation code | Included |
| Experimental fine-tuning datasets | Not distributed |
| Property-specific fine-tuned checkpoints | Not distributed |
| Agent and molecular-search reference code | Included |
| Complete study candidate pools | Not distributed; schema examples are included |

Predictions from the authors' original property models can be queried through
the [AIonopedia online service](https://ai4gs.suat-sz.edu.cn) without
distributing those fine-tuned checkpoints.

## Repository layout

```text
AIonopedia-public/
|-- data_processing/                 # private pretraining-data construction
|-- modeling/                        # shared and stage-specific model definitions
|-- pretraining/                     # distributed Qwen3-0.6B pretraining entry point
|-- finetuning/
|   `-- dataset_preparation/         # prompt construction and leakage-controlled splits
|-- agent_demo/                      # six-tool Agent and molecular-search workflow
|-- environment-pretraining.yml     # released pretraining environment
|-- environment-finetuning.yml      # property fine-tuning environment
|-- environment-agent.yml           # Windows/CUDA 12.1 Agent environment
`-- README.md
```

Detailed documentation is organized by component:

- [Data processing](data_processing/README.md)
- [Model architecture](modeling/README.md)
- [Pretraining](pretraining/README.md)
- [Fine-tuning](finetuning/README.md)
- [Fine-tuning data preparation](finetuning/dataset_preparation/README.md)
- [Agent demo](agent_demo/README.md)

Run the documented commands from the repository root unless a component README
states otherwise.

## Installation

Three environments are provided so that each workflow uses the versions under
which it was validated. Keeping the configurations stage-specific improves
reproducibility; the saved adapters and custom checkpoints remain compatible
across stages.

For private data processing and released pretraining, use Python 3.12.9,
PyTorch 2.6.0 with CUDA 12.4, Transformers 4.52.4, and PEFT 0.14.0:

```bash
conda env create --file environment-pretraining.yml
conda activate aionopedia-pretraining
```

For property fine-tuning, use the corresponding Python 3.12.9 and Linux/CUDA
12.4 stack with Transformers 4.52.4 and PEFT 0.15.2:

```bash
conda env create --file environment-finetuning.yml
conda activate aionopedia-finetuning
```

For local property inference and the Agent demo, use the validated Windows
stack: Python 3.12.11, PyTorch 2.5.1 with CUDA 12.1, Transformers 4.53.2, PEFT
0.15.1, OpenAI 2.3.0, and LangChain 0.3.27.

```bash
conda env create --file environment-agent.yml
conda activate aionopedia-agent
```

Users with a different CUDA installation or a CPU-only system should select a
compatible PyTorch build. Operating system, GPU architecture, driver, and
parallel kernel differences can still produce small floating-point changes;
the environment files record known-working configurations rather than promise
bitwise identity across hardware.

Agent image recognition additionally requires `DECIMER==2.8.0`. Linux
fingerprint-cache generation requires `chemfp==4.2`, whereas normal Agent use
can consume precomputed caches without `chemfp`. These larger or
platform-specific optional dependencies are not installed by
`environment-agent.yml`; see [agent_demo/README.md](agent_demo/README.md).

## Workflow

### 1. Construct private pretraining inputs

Provide four one-column SMILES CSV files and run the orchestrated pipeline:

```bash
python data_processing/run_pipeline.py \
  --source-dir /path/to/private_smiles_csvs \
  --work-dir /path/to/private_generated_data \
  --samples-per-task 700000 \
  --seed 42
```

The pipeline creates the private prompt/label NPZ and molecular-graph
dictionary required by pretraining. It refuses to overwrite existing outputs.
The source collections and all generated artifacts remain outside version
control. See [data_processing/README.md](data_processing/README.md) for the
schemas, exact execution order, output layout, and procedure-level
reproducibility limitations.

### 2. Pretrain AIonopedia

The released model was trained on one node with eight GPUs and one process per
GPU:

```bash
torchrun --nproc_per_node=8 \
  pretraining/pretrain_without_property_qwen0.6b.py \
  --data-dir /path/to/private_generated_data \
  --output-dir pretraining_outputs/AIonopedia
```

The script defaults to `Qwen/Qwen3-0.6B` and retains the historical training
objective, monitoring behavior, 71-output pretraining head, and modular
checkpoint layout required for compatibility with the released weights. See
[pretraining/README.md](pretraining/README.md) for the full configuration.

### 3. Prepare data and fine-tune property models

Fine-tuning CSVs use exactly two columns, `Prompt,label`. Public utilities build
the four supported prompt forms and generate grouped k-fold or special
cation-anion holdout splits:

```bash
python finetuning/dataset_preparation/build_prompts.py \
  /path/to/private_raw_property.csv \
  finetuning_data/property_all.csv

python finetuning/dataset_preparation/split_data.py kfold \
  --input finetuning_data/property_all.csv \
  --output-dir finetuning_data/property_cation_split \
  --folds 5 \
  --group-by cation \
  --seed 42
```

The training entry points support a Hugging Face pretrained checkpoint or a
checkpoint produced locally by the public pretraining script. They cover
grouped five-fold training, repeated special-split training, and final
all-data training. The original experimental datasets and resulting fine-tuned
weights remain private. See [finetuning/README.md](finetuning/README.md).

### 4. Run the Agent demo

The Agent coordinates six tools for literature search, PubChem name-to-SMILES
resolution, molecule/image processing, property prediction, ionic-liquid
candidate search, and local Python calculations. Start it with an
OpenAI-compatible API credential:

```bash
export OPENROUTER_API_KEY="your_openrouter_key"
python agent_demo/new_agent.py "Find an ionic liquid for toluene."
```

Property prediction and candidate search additionally require user-trained
property checkpoints and user-provided candidate pools. Configure them with
`AIONOPEDIA_AGENT_WEIGHTS_DIR` and `AIONOPEDIA_CANDIDATE_DATA_DIR`. The Agent
documentation includes Bash and PowerShell setup, two-profile candidate-pool
schemas, Windows fingerprint caches, checkpoint layout, image examples, and
seven complete reasoning traces:

- [Agent documentation](agent_demo/README.md)
- [Complete Agent traces](agent_demo/agent_reasoning_demo.txt)

## Reproducibility and privacy

The public code preserves checkpoint-sensitive historical behavior where a
seemingly harmless cleanup would change the released model's training or
inference trajectory. These compatibility decisions are documented next to the
relevant implementation and in the component READMEs.

The repository intentionally excludes:

- source and generated pretraining datasets;
- experimental fine-tuning datasets;
- property-specific fine-tuned checkpoints and normalization statistics;
- complete Agent candidate pools and generated fingerprint caches; and
- API credentials and local runtime configuration.

The included CSV rows and PNG files are small documentation examples only.
They are not representative subsets of the private study datasets.

## License

This repository is released under the [MIT License](LICENSE).
