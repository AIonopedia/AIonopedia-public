# Fine-tuning data preparation

The experimental fine-tuning datasets are not included in this repository. These
scripts define the required CSV schemas, reproduce the four prompt layouts used by
AIonopedia, and create leakage-controlled train/test splits for private or user-supplied
data.

Run all commands from the repository root.

The split commands never modify the original prompt CSV. Keep that unsplit file:
after split-based model and hyperparameter selection, it is the input to
`finetuning/finetune_all_qwen0.6b.py` for the final all-data model.

## 1. Build prompts

`build_prompts.py` accepts either one CSV or a directory tree of CSV files. Input
columns use lowercase names, molecular structures are SMILES without whitespace,
temperatures are numeric values in kelvin without a trailing `K`, and `label` is the
numeric regression target.

| Prompt type | Required input columns | Generated prompt |
| --- | --- | --- |
| `il-temperature` | `temperature,cation,anion,label` | `temperature <T>K cation <cation> anion <anion>` |
| `il` | `cation,anion,label` | `cation <cation> anion <anion>` |
| `solute-il` | `solute,temperature,cation,anion,label` | `solute <solute> temperature <T>K cation <cation> anion <anion>` |
| `solute-solvent` | `solute,temperature,solvent,label` | `solute <solute> temperature <T>K solvent <solvent>` |

The output always contains exactly two columns: `Prompt,label`. Labels are validated
but otherwise preserved; property-specific unit conversions or transformations must be
performed before running this script. In particular, viscosity must use
`log10(viscosity in mPa*s)` as its label, not the raw viscosity value. The training
scripts normalize that transformed label, and the Agent applies the corresponding
inverse transformation after prediction.

The prompt type is detected from the header by default:

```bash
python finetuning/dataset_preparation/build_prompts.py \
  private_data/raw_property.csv \
  finetuning_data/property_all.csv
```

To process every CSV under a directory while preserving its relative structure:

```bash
python finetuning/dataset_preparation/build_prompts.py \
  private_data/raw \
  finetuning_data/formatted
```

Use `--prompt-type` to require one specific schema instead of automatic detection.
Existing output files are never overwritten.

## 2. Grouped k-fold splits

The split unit depends on both `--group-by` and the prompt layout:

| `--group-by` | Ionic-liquid prompts | Solute-solvent prompts |
| --- | --- | --- |
| `cation` | cation | solvent |
| `cation-anion` | cation-anion pair | solute-solvent pair |
| `ternary` | solute-cation-anion triple; only valid for `solute-il` | not supported |

For example, a five-fold cation split is generated with:

```bash
python finetuning/dataset_preparation/split_data.py kfold \
  --input finetuning_data/transfer_all.csv \
  --output-dir finetuning_data/transfer_cation_split \
  --folds 5 \
  --group-by cation \
  --seed 42
```

The output structure is:

```text
finetuning_data/transfer_cation_split/
├── fold1/
│   ├── train_transfer_fold_1.csv
│   └── test_transfer_fold_1.csv
├── fold2/
│   ├── train_transfer_fold_2.csv
│   └── test_transfer_fold_2.csv
└── ...
```

All rows belonging to the same split unit remain in the same fold, so the selected
chemical group cannot occur in both train and test for a fold. Group shuffling requires
scikit-learn 1.6 or newer; the released environment pins scikit-learn 1.6.1.

## 3. Special split

A special split holds out every row containing one exact ionic liquid. For a
`solute-il` dataset, this means that all solutes and temperatures associated with the
specified cation-anion pair are placed in the test file.

```bash
python finetuning/dataset_preparation/split_data.py special \
  --input finetuning_data/solvation_all.csv \
  --output-dir finetuning_data/special_il \
  --cation '<exact-cation-SMILES>' \
  --anion '<exact-anion-SMILES>'
```

This produces `train_solvation.csv` and `test_solvation.csv`. Matching is based on the
exact SMILES strings in the CSV; the script does not canonicalize structures. The
special mode rejects solute-solvent datasets and refuses to create an empty train or
test split.

## Privacy and overwrite behavior

The scripts contain no dataset values and do not download data. Input data and all
generated fine-tuning CSV files should remain outside version control. Every command
checks all target paths before publishing its outputs and refuses to overwrite an
existing file.
