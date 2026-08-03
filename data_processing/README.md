# Data processing

This directory contains the reference pipeline used to construct the private
pretraining inputs for AIonopedia. The source molecule collections, generated
intermediate files, instantiated pretraining corpus, and graph dictionary are
not distributed with the repository.

The scripts document the preprocessing and sampling procedure. They can also
be run with user-provided molecule collections that follow the input schema,
but they do not reconstruct the exact private corpus used to train the
released checkpoint.

Run this pipeline in the repository-level pretraining environment:

```bash
conda env create --file environment-pretraining.yml
conda activate aionopedia-pretraining
```

The same environment is used for model pretraining, so no environment switch
is required after constructing the data artifacts.

## Pipeline

```mermaid
flowchart LR
    A["Four private SMILES CSV files<br/>cation / anion / solute / organic solvent"]

    A --> B["property_tensor_generate.py"]
    A --> C["smiles_to_graph_generate.py"]
    A --> D["2.8m_csv_generate.py"]

    B --> E["Four property-tensor PKLs<br/>(private intermediate files)"]
    C --> F["Molecular-graph dictionary<br/>(private pretraining input)"]
    D --> G["Virtual-system CSV<br/>(private intermediate file)"]

    E --> H["synthesize_data.py"]
    G --> H
    H --> I["Prompt/label NPZ<br/>(private pretraining input)"]

    F --> J["Pretraining"]
    I --> J
```

Property tensors, molecular graphs, and virtual samples can be generated
independently from the same four SMILES files. Prompt/label synthesis then
combines the property tensors with the virtual-system CSV. The resulting NPZ
and the separately generated graph dictionary are the two data inputs to
pretraining.

`run_pipeline.py` executes the independent stages sequentially for predictable
logging, followed by prompt/label synthesis.

## Private input schema

`--source-dir` must contain these four CSV files:

| File | Contents |
| --- | --- |
| `pretrain_cation_smiles.csv` | Cation SMILES |
| `pretrain_anion_smiles.csv` | Anion SMILES |
| `pretrain_solute_smiles.csv` | Solute SMILES |
| `pretrain_organic_solvent_smiles.csv` | Organic-solvent SMILES |

Every file must have exactly one column named `smiles`, with no empty or
duplicate entries. The files themselves are not part of the public release.

### Minimal examples

All four input files use the same one-column format. The following three-row
example is taken from the cation collection used in this work and illustrates
the required format only; the complete collections are not distributed.

`pretrain_cation_smiles.csv`:

```csv
smiles
CCCC[NH2+]CCO[N+](=O)[O-]
CC[N+](CC(C)O)(CC(C)O)CC(C)O
CCOC(C)(F)C[N+](C)(C)C
```

## Execution order

| Order | Stage | Script | Main output |
| --- | --- | --- | --- |
| 1 | `property_tensors` | `property_tensor_generate.py` | Four molecular-property PKLs |
| 2 | `molecular_graphs` | `smiles_to_graph_generate.py` | `smiles_to_graph_new_fixed.pkl` |
| 3 | `virtual_samples` | `2.8m_csv_generate.py` | `2.8m_simple.csv` |
| 4 | `training_archive` | `synthesize_data.py` | Qwen prompt/label NPZ |

Stages 1--3 are independent. Stage 4 requires the outputs of stages 1 and 3.

## Run the pipeline

Run commands from the repository root so relative paths remain easy to read:

```bash
python data_processing/run_pipeline.py \
  --source-dir /path/to/private_smiles_csvs \
  --work-dir /path/to/private_generated_data \
  --samples-per-task 700000 \
  --seed 42
```

Alternatively, place the four private input files in the default `pretrain/`
directory and run the pipeline without path arguments:

```bash
python data_processing/run_pipeline.py
```

After a complete run from the repository root, the relevant directory
structure is:

```text
AIonopedia-public/
|-- data_processing/
|   |-- 2.8m_csv_generate.py
|   |-- property_tensor_generate.py
|   |-- run_pipeline.py
|   |-- smiles_to_graph_generate.py
|   |-- synthesize_data.py
|   `-- README.md
|-- pretrain/                          # private source data
|   |-- pretrain_cation_smiles.csv
|   |-- pretrain_anion_smiles.csv
|   |-- pretrain_solute_smiles.csv
|   `-- pretrain_organic_solvent_smiles.csv
`-- pretrain_newver/                   # private generated data
    |-- new_pretrain_cation_tensor.pkl
    |-- new_pretrain_anion_tensor.pkl
    |-- new_pretrain_solute_tensor.pkl
    |-- new_pretrain_organic_solvent_tensor.pkl
    |-- smiles_to_graph_new_fixed.pkl
    |-- 2.8m_simple.csv
    `-- simple_prompts_and_labels_2.8m_68dim_norm_qwen.npz
```

Both private directories are excluded by the repository `.gitignore`.

On Windows PowerShell, the same command can be written on one line or use the
PowerShell backtick as the line-continuation character.

Inspect the commands without executing them:

```bash
python data_processing/run_pipeline.py \
  --source-dir /path/to/private_smiles_csvs \
  --work-dir /path/to/private_generated_data \
  --plan-only
```

Run selected stages while preserving the canonical dependency order:

```bash
python data_processing/run_pipeline.py \
  --source-dir /path/to/private_smiles_csvs \
  --work-dir /path/to/private_generated_data \
  --steps molecular_graphs virtual_samples
```

The orchestrator checks all selected output paths before starting. It never
overwrites an existing artifact. To resume, select only unfinished stages or
use a new work directory.

The individual stage scripts follow the same rule. They use exclusive output
creation, remove files created by a failed invocation, and never replace an
existing private artifact. Regeneration therefore requires a new output path or
an explicit, manual decision to remove the old artifact first.

## Stage descriptions

### Molecular properties

`property_tensor_generate.py` computes the 21 RDKit descriptors used during
pretraining and stores them as `torch.float16` tensors. The source CSVs contain
only SMILES; no legacy embedding values are required.

### Molecular graphs

`smiles_to_graph_generate.py` constructs the 35-dimensional node features and
11-dimensional edge features used during pretraining. Historical feature
behavior is intentionally retained where changing it would make the graph
preprocessing inconsistent with the released pretrained weights. Zero-edge
molecules use `edge_index` shape `(2, 0)` and `edge_attr` shape `(0, 11)`.

The generated graph dictionary is private and is not released.

### Virtual-system sampling

`2.8m_csv_generate.py` samples four equally sized virtual tasks from much
larger implicit component-combination spaces. It independently shuffles the
component pools and uses synchronized `itertools.cycle` iterators for balanced
coverage without constructing the full Cartesian products.

This shortcut requires the cation/anion pool sizes and the
solute/organic-solvent pool sizes to be coprime. Otherwise synchronized cycles
visit only part of the Cartesian product. The script checks this requirement
and also rejects a sample budget that would repeat a pair.

The seed makes a newly instantiated corpus reproducible. The historical script
did not record the random state used for the private training corpus, so the
reference implementation reproduces the procedure rather than the exact row
ordering of that corpus.

### Prompt and label synthesis

`synthesize_data.py` converts the four task groups into Qwen-style prompts and
68-dimensional labels. Each property dictionary is standardized independently
before labels are assembled. The output contains three 21-dimensional
molecular-property blocks, normalized temperature, and a four-dimensional task
indicator.

## Output policy

All files produced by this directory are private data artifacts and should be
excluded from version control. Only the preprocessing code and documentation
belong in the public repository.
