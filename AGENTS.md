# Repository Guidelines

## Project Structure & Module Organization

AIonopedia is organized by research stage. `data_processing/` builds private pretraining artifacts; `modeling/` contains shared, pretraining, fine-tuning, and multimodal model definitions; `pretraining/` and `finetuning/` provide training entry points. Prompt construction and leakage-controlled splits live in `finetuning/dataset_preparation/`. `agent_demo/` contains the six-tool agent, molecular search utilities, and small CSV/PNG examples. Each component has a local `README.md`; update it when changing that component's interface or workflow.

## Build, Test, and Development Commands

There is no package build target. Create the environment matching the workflow:

```bash
conda env create --file environment-pretraining.yml
conda activate aionopedia-pretraining
python -m compileall data_processing modeling pretraining finetuning agent_demo
```

Use `environment-finetuning.yml` for property training and `environment-agent.yml` for the Agent demo. Inspect preprocessing without producing large artifacts:

```bash
python data_processing/run_pipeline.py --source-dir /path/to/csvs \
  --work-dir /path/to/output --plan-only
```

Run the Agent with `python agent_demo/new_agent.py "Find an ionic liquid for toluene."` after configuring the credentials and local checkpoints described in `agent_demo/README.md`.

## Coding Style & Naming Conventions

Follow the existing Python style: four-space indentation, `snake_case` for modules/functions/variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Add type hints and short docstrings to public functions and classes. Prefer `pathlib.Path`, explicit argument validation, and `argparse` for command-line interfaces. Preserve documented checkpoint-sensitive behavior and historical entry-point names.

## Testing Guidelines

No automated test suite or coverage threshold is currently configured. At minimum, run `compileall` and exercise the changed CLI with `--help`, `--plan-only`, or a small synthetic fixture. If adding tests, place them under `tests/` and name files `test_<module>.py`; keep fixtures small and free of private research data.

## Commit & Pull Request Guidelines

The short history uses concise, imperative subjects such as `AIonopedia definition update`. Keep each commit focused and explain compatibility-impacting decisions in the body. Pull requests should summarize the affected workflow, list validation commands, link related issues, and update the relevant README. Include screenshots only for Agent image/UI changes; never attach private datasets, checkpoints, generated caches, API keys, or `.env` files.
