# Agent demo

This directory contains a reference implementation of the AIonopedia agent and
its molecule-search workflow. The property-specific fine-tuned checkpoints and
the full candidate pools used in the study are not distributed. Users must
fine-tune the property models and construct their own candidate pools before
using the search results for scientific analysis.

## Agent capabilities

`new_agent.py` coordinates six tools through an OpenAI-compatible chat model:

| Tool | Purpose | Main requirements and limitations |
| --- | --- | --- |
| `web_searcher` | Searches scholarly literature for scientific facts, names, abbreviations, and supporting references, then returns a concise answer with one reference. | Requires `SERPER_API_KEY`; `SEMANTIC_SCHOLAR_API_KEY` is optional but improves abstract retrieval. It is intended for literature evidence, not direct SMILES lookup. |
| `pubchem_name_to_smiles_converter` | Resolves a full chemical or ionic-liquid component name through PubChem and returns a charge-checked SMILES string. | Requires network access to PubChem. Short abbreviations may be ambiguous, so full chemical names are preferred. |
| `molecule_processor` | Canonicalizes an input SMILES with RDKit or recognizes a molecular structure from a local image and then canonicalizes the result. | SMILES mode requires RDKit. Image mode additionally requires DECIMER and may be slow when its model is loaded for the first time. |
| `property_calculator` | Predicts solvation, transfer, density, surface tension, viscosity, melting point, hydration, or organic-solvent transfer for user-specified systems. | Requires user-trained property checkpoints. Hydration is calculated as solvation plus transfer. The original fine-tuned checkpoints are not distributed. |
| `optimal_ionic_liquid_searcher` | Searches for an optimal solute for a fixed ionic liquid, or an optimal cation-anion pair for a fixed solute, using model scoring, local candidate expansion, and PubChem expansion. | Requires user-trained checkpoints and the candidate pools documented below. Search results depend on both the model and supplied candidate data. |
| `code_interpreter` | Executes short Python snippets for calculations, parsing, or local scientific analysis. | It executes in the host Python process and is not an OS-level sandbox. Enable it only in a trusted local environment and do not pass untrusted code. |

Example tasks include:

- finding literature-supported ionic-liquid abbreviations or chemical facts;
- converting a full compound name, a SMILES string, or a molecule image to
  canonical SMILES;
- predicting one supported property for an ionic-liquid or organic-solvent
  system;
- searching candidate solutes or ionic liquids under a maximum/minimum
  objective; and
- performing small supporting calculations with Python.

## Optional dependencies

The repository-level `environment-agent.yml` installs the core Agent runtime.
It follows the Python 3.12.11, PyTorch 2.5.1/CUDA 12.1, Transformers 4.53.2,
PEFT 0.15.1, OpenAI 2.3.0, and LangChain 0.3.27 Windows environment used to
validate this Agent release. Create it from the repository root with:

```bash
conda env create --file environment-agent.yml
conda activate aionopedia-agent
```

Image recognition is optional and requires DECIMER in addition to that
environment:

```bash
pip install DECIMER==2.8.0
```

Generating local PubChem fingerprint caches requires `chemfp==4.2` on Linux.
It is intentionally not part of the core environment because this project used
precomputed caches when running the Agent on Windows. Install it separately on
the Linux cache-generation machine, following the chemfp distribution
instructions. Normal Agent use does not require `chemfp` when the documented
cache files are present.

## Runtime configuration

| Environment variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | OpenRouter credential. When set, the default endpoint is `https://openrouter.ai/api/v1`. |
| `OPENAI_API_KEY` | OpenAI or OpenAI-compatible credential. When used without `OPENAI_BASE_URL`, requests are sent to the OpenAI endpoint. |
| `OPENAI_BASE_URL` | Optional endpoint override. Required when `OPENAI_API_KEY` is used with a third-party OpenAI-compatible provider. |
| `AIONOPEDIA_AGENT_MODEL` | Optional model identifier. Defaults depend on the selected credential type. |
| `SERPER_API_KEY` | Required by the scholarly literature search tool. |
| `SEMANTIC_SCHOLAR_API_KEY` | Optional Semantic Scholar credential for enriched literature results. |
| `AIONOPEDIA_BASE_MODEL` | Optional local path or Hugging Face identifier for the Qwen base model; defaults to `Qwen/Qwen3-0.6B`. |
| `AIONOPEDIA_AGENT_WEIGHTS_DIR` | Parent directory containing the user-trained property checkpoints. |
| `AIONOPEDIA_CANDIDATE_DATA_DIR` | Root of the user-provided primary/secondary candidate pools. |

### Bash configuration example

The default provider configuration uses OpenRouter:

```bash
# Required for the Agent's OpenAI-compatible chat model.
export OPENROUTER_API_KEY="your_openrouter_key"
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"
export AIONOPEDIA_AGENT_MODEL="openai/gpt-5"

# Required only when web_searcher is enabled.
export SERPER_API_KEY="your_serper_key"

# Optional: enriches literature results with Semantic Scholar metadata.
# export SEMANTIC_SCHOLAR_API_KEY="your_semantic_scholar_key"

# Optional if Qwen/Qwen3-0.6B can be downloaded from Hugging Face.
# A local directory avoids downloading the base model at startup.
export AIONOPEDIA_BASE_MODEL="/path/to/Qwen3-0.6B"

# Required only for property prediction and molecule optimization.
export AIONOPEDIA_AGENT_WEIGHTS_DIR="/path/to/property_checkpoints"
export AIONOPEDIA_CANDIDATE_DATA_DIR="/path/to/candidate_data"

python agent_demo/new_agent.py "Find an ionic liquid for toluene."
```

### PowerShell configuration example

```powershell
# Required for the Agent's OpenAI-compatible chat model.
$env:OPENROUTER_API_KEY = "your_openrouter_key"
$env:OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
$env:AIONOPEDIA_AGENT_MODEL = "openai/gpt-5"

# Required only when web_searcher is enabled.
$env:SERPER_API_KEY = "your_serper_key"

# Optional: enriches literature results with Semantic Scholar metadata.
# $env:SEMANTIC_SCHOLAR_API_KEY = "your_semantic_scholar_key"

# Optional if Qwen/Qwen3-0.6B can be downloaded from Hugging Face.
$env:AIONOPEDIA_BASE_MODEL = "C:\path\to\Qwen3-0.6B"

# Required only for property prediction and molecule optimization.
$env:AIONOPEDIA_AGENT_WEIGHTS_DIR = "C:\path\to\property_checkpoints"
$env:AIONOPEDIA_CANDIDATE_DATA_DIR = "C:\path\to\candidate_data"

python agent_demo\new_agent.py "Find an ionic liquid for toluene."
```

To use another OpenAI-compatible provider, set `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, and `AIONOPEDIA_AGENT_MODEL` to values supported by that
provider, and leave `OPENROUTER_API_KEY` unset. Do not set both API-key
variables: the code gives `OPENROUTER_API_KEY` priority when both are present.

```bash
# Bash: alternative OpenAI-compatible provider
unset OPENROUTER_API_KEY
export OPENAI_API_KEY="your_provider_key"
export OPENAI_BASE_URL="https://your-provider.example/v1"
export AIONOPEDIA_AGENT_MODEL="your-provider-model"
```

```powershell
# PowerShell: alternative OpenAI-compatible provider
Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
$env:OPENAI_API_KEY = "your_provider_key"
$env:OPENAI_BASE_URL = "https://your-provider.example/v1"
$env:AIONOPEDIA_AGENT_MODEL = "your-provider-model"
```

The scripts read environment variables from the current process. They do not
automatically load a `.env` file. Never paste real keys into the Python source,
README, or files committed to version control. PowerShell `$env:...` assignments
and Bash `export` commands above apply to the current shell session.

The exact agent prompts and legacy Top-5 result labels are retained for
compatibility with the agent traces reported in the paper.

## Running the agent

The quoted positional argument is the user's natural-language request:

```bash
python agent_demo/new_agent.py \
  "Please report the solvation and transfer free energies of 1-hexene in Nip311 DEP at 298.15 K."
```

`new_agent.py` also accepts four optional command-line arguments:

| Argument | Meaning |
| --- | --- |
| `--image PATH` | Attach a local image to the request. Repeat the option to attach multiple images, for example a molecular structure and a comparison plot. |
| `--max-iterations N` | Set the maximum number of Agent reasoning iterations before the safety cutoff. The default is `30`; one iteration may contain more than one tool call. |
| `--temperature VALUE` | Set the OpenAI-compatible chat model's sampling temperature. The default is `0.0` for the most reproducible behavior supported by the provider. |
| `--no-trace` | Hide the Agent's step-by-step thought/tool trace in the terminal. The final answer is still printed; progress emitted directly by a local tool may still appear. |

For example, a request that uses two local images can be started with:

```bash
python agent_demo/new_agent.py \
  "Identify the ionic liquid, analyze the adsorption plot, and convert the reported capacity to mol/mol." \
  --image agent_demo/png_examples/ions.png \
  --image agent_demo/png_examples/graph.png \
  --max-iterations 30 \
  --temperature 0
```

Both example images are included in the repository:

```text
agent_demo/png_examples/
|-- ions.png
`-- graph.png
```

They are the molecular-structure image and adsorption plot used in Example 7
of `agent_reasoning_demo.txt`. Replace these paths with the user's own images
for a new analysis.

Seven complete study-style runs are retained in
[`agent_reasoning_demo.txt`](agent_reasoning_demo.txt). Together they show all
six registered tools in operation: literature search, PubChem name-to-SMILES
conversion, SMILES/image processing, property prediction, ionic-liquid
candidate search, and local Python calculations. The file includes the input
queries, reasoning/tool traces, observations, and final answers; it is kept
separate so this README remains concise.

## Candidate-pool roles

Each dataset profile contains two CSV files with the same columns:

```csv
cation_smiles,anion_smiles
CCCC[N+]1(C)CCCC1,N#C[B-](C#N)(C#N)C#N
```

The files have different roles:

- `initial_solvation_candidates.csv` contains ionic liquids obtained from the
  user's solvation data. These rows form the initial candidates scored before
  beam search.
- `deduplicated_il_candidates.csv` contains unique ionic-liquid pairs collected
  from all data available to the user. It is the local pool used for similarity
  expansion.

`solute_candidates.csv` is shared by both profiles and contains one required
column:

```csv
solute_smiles
C1COCCO1
```

The repository includes only a few real molecular rows under
`candidate_pool_examples/` to document these schemas. They are illustrative
records, not a release or representative subset of the study datasets, and are
not sufficient to reproduce the reported search results.

## Two-profile layout

Prepare a private directory with this layout:

```text
candidate_data/
├── solute_candidates.csv
├── primary/
│   ├── initial_solvation_candidates.csv
│   └── deduplicated_il_candidates.csv
└── secondary/
    ├── initial_solvation_candidates.csv
    └── deduplicated_il_candidates.csv
```

Rows in each ionic-liquid CSV must be unique by the complete
`(cation_smiles, anion_smiles)` pair. Point the demo to this directory before
starting it:

Conceptually, users can construct the two files as follows; the exact source
tables remain user-specific:

```python
initial_solvation_candidates = solvation_data[
    ["cation_smiles", "anion_smiles"]
].drop_duplicates()

deduplicated_il_candidates = all_user_data[
    ["cation_smiles", "anion_smiles"]
].drop_duplicates()
```

Here, `all_user_data` denotes the union of every user-owned property/data table
that contributes ionic-liquid species. Deduplication is by the complete IL
pair, not by cations and anions independently.

Paths can also be supplied directly to `MoleculeSearcher` with
`candidate_data_root`, or with a custom `dataset_profiles` mapping and
`solute_csv` path. Set `AIONOPEDIA_BASE_MODEL` if the Qwen base model should be
loaded from a local directory instead of `Qwen/Qwen3-0.6B`.

```python
searcher = MoleculeSearcher(
    tokenizer,
    dataset_profiles={
        "primary": {
            "initial_solvation_csv": "/data/primary/initial_solvation_candidates.csv",
            "local_expansion_csv": "/data/primary/deduplicated_il_candidates.csv",
        },
        "secondary": {
            "initial_solvation_csv": "/data/secondary/initial_solvation_candidates.csv",
            "local_expansion_csv": "/data/secondary/deduplicated_il_candidates.csv",
        },
    },
    solute_csv="/data/solute_candidates.csv",
)
```

## Search flow

With the demo's default `from_solvation_dataset="split"` mode, the search is:

```text
primary/initial_solvation_candidates.csv
        │ score all initial IL candidates
        ▼
      top beam
        │
        ├─ if more than 50% of the beam contains a switch-trigger SMILES:
        │     rebuild the initial beam from the secondary profile
        │
        ▼
local similarity expansion from the active profile's
deduplicated_il_candidates.csv
        │ score, deduplicate, and retain the beam
        ▼
optional PubChem similarity expansion
        │ score, deduplicate, and rank
        ▼
initial, first-round, and final Top-5 results
```

The switch comparison canonicalizes both the configured trigger SMILES and the
candidate cation/anion SMILES. The condition is strictly greater than `0.5`, as
in the original workflow. Switching changes both the initial solvation pool and
the local deduplicated-IL expansion pool to the secondary profile.
`SWITCH_TO_NEW_DATASET_SMILES` remains explicit in `molecule_searcher.py` to
preserve this routing behavior; these two trigger SMILES are not substitutes
for either candidate dataset.

For compatibility with the agent traces reported in the paper, `new_agent.py`
retains the original result labels verbatim. In those legacy labels,
`Solvation dataset Top5` is the initial solvation candidate pool,
`Original dataset Top5` is the first local expansion based on the active
deduplicated-IL pool, and `PubChem search results Top5` is the broader PubChem
expansion.

When `from_solvation_dataset` is disabled, initial ionic-liquid candidates come
from `deduplicated_il_candidates.csv` and expansion proceeds through PubChem.

## Optional fingerprint cache

The local similarity search uses the 881-bit PubChem-style fingerprint provided
by `chemfp`. In the environment used for this project, `chemfp` 4.2 is available
on Linux but not Windows. `precompute_pubchem_fingerprints.py` therefore allows
the expensive/unsupported fingerprint step to be completed once on Linux and
the resulting caches to be used when the Agent runs on Windows.

On a Linux machine with `chemfp` 4.2 installed, generate one cache for each
candidate profile:

```bash
python agent_demo/precompute_pubchem_fingerprints.py \
  --dataset-dirs /path/to/candidate_data/primary /path/to/candidate_data/secondary
```

This writes the following generated files without modifying the input candidate
CSVs:

```text
candidate_data/
├── primary/
│   └── pubchem_fingerprint_cache_881.csv
└── secondary/
    └── pubchem_fingerprint_cache_881.csv
```

Each cache maps a canonical ion SMILES to its 881-bit fingerprint string. Copy
the candidate-data directory, including both cache files, to the Windows
machine. `MoleculeSearcher` automatically looks for
`pubchem_fingerprint_cache_881.csv` beside each profile's two candidate CSVs.
If `chemfp` cannot be imported on Windows, the searcher uses these cached values
instead.

The default command writes only the standalone cache and does not overwrite or
rewrite either candidate CSV. `--write-dataset-copies` is optional and creates
additional `*_with_pubchem_fps.csv` files; these copies are not required by the
Agent. Cache files are generated artifacts and are not included in this
repository.

## Property checkpoints

Each property checkpoint directory must include its adapter, multimodal module
weights, and `normalization.json`. `MoleculeSearcher` reads `mean` and `std`
from that checkpoint-local JSON file to restore predictions to physical units.
Set `AIONOPEDIA_AGENT_WEIGHTS_DIR` to the `property_checkpoints/` directory in
the following layout:

```text
property_checkpoints/
|-- solvation_all/
|   |-- adapter_config.json
|   |-- adapter_model.safetensors
|   |-- GNN_state_dict.pt
|   |-- projector_gnn_state_dict.pt
|   |-- projector_llm_state_dict.pt
|   |-- projector_temp_state_dict.pt
|   |-- embedding_property_state_dict.pt
|   |-- graph_merge_encoder_state_dict.pt
|   |-- decoder1_state_dict.pt
|   |-- decoder2_state_dict.pt
|   |-- fc_out_state_dict.pt
|   |-- segment_embeddings.pt
|   `-- normalization.json
|-- transfer_all/            # same file layout
|-- density_all/             # same file layout
|-- tension_all/             # same file layout
|-- viscosity_all/           # same file layout
|-- melt_all/                # same file layout
`-- transfer_organic_all/    # same file layout
```

`adapter_model.bin` may be used instead of `adapter_model.safetensors`.
`normalization.json` must contain the label mean and sample standard deviation
from the same training rows used for that checkpoint:

```json
{
  "mean": 0.0,
  "std": 1.0
}
```

The numbers above only illustrate the JSON schema. Each user-trained property
model must retain its own statistics. For `viscosity_all`, `mean` and `std` must
be computed from `log10(viscosity in mPa*s)` labels; the calculator denormalizes in
that space and then exponentiates the result to report mPa*s. Hydration has no
separate checkpoint; the calculator obtains it by adding the solvation and
transfer predictions.

To query predictions from the authors' original unreleased models, visit
[the AIonopedia online service](https://ai4gs.suat-sz.edu.cn).
