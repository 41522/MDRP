# MDRP: Memory-Driven Role-Playing

Code and data resources for the paper:

**Memory-Driven Role-Playing: Evaluation and Enhancement of Persona Knowledge Utilization in LLMs**

- Authors: Kai Wang, Haoyang You, Yang Zhang, Zhongjie Wang
- arXiv: https://arxiv.org/abs/2603.19313

## Overview

This repository contains the MRPrompt-based data construction and evaluation pipeline used in our paper on memory-driven role-playing for large language models.

The released code focuses on four evaluation dimensions of persona-memory utilization:

- `MA`: Memory-Anchoring
- `MS`: Memory-Selecting
- `MB`: Memory-Bounding
- `ME`: Memory-Enacting

For each dimension, the repository includes task data, generation scripts, formatting utilities, reward-model evaluation scripts, and score aggregation code.

## Repository Structure

```text
MDRP/
|-- MRPrompt/
|   |-- new_datasets/          # character/profile construction and data distribution
|   |-- eval_MA/               # Memory-Anchoring
|   |-- eval_MB/               # Memory-Bounding
|   |-- eval_ME/               # Memory-Enacting
|   `-- eval_MS/               # Memory-Selecting
|-- metric_rubric.py           # metric descriptions and scoring rubrics
|-- requirements.txt
`-- README.md
```

Each evaluation module typically contains:

- `data/`: input character profiles and evaluation dialogues
- `data_construction/`: scripts for building or transforming task data
- `src/`: generation, formatting, evaluation, and scoring scripts
- `results/`: model outputs and intermediate files
- `config.json`: local runtime configuration

## Evaluation Dimensions

- `MA` (Memory-Anchoring): tests whether the model relies on task-provided memory rather than pretrained identity priors.
- `MS` (Memory-Selecting): tests whether the model can use scene facets selectively and faithfully.
- `MB` (Memory-Bounding): tests whether the model respects temporal and memory boundaries.
- `ME` (Memory-Enacting): tests whether memory-grounded responses remain coherent and natural.

Detailed metric definitions and bilingual rubrics are provided in `metric_rubric.py`.

## Setup

1. Create a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Update the `config.json` file under the module you want to run, for example:

```json
{
  "api_key": "",
  "base_url": "",
  "language": "zh",
  "temperature_generation": 0.7,
  "temperatur_rm": 0.0,
  "model_generation": "qwen3-4b",
  "model_rm": "gpt-4.1-mini",
  "local_model_path": "",
  "disable_thinking": true,
  "openai_reasoning_effort_when_disable": "none"
}
```

## Quick Start

Example: run the Memory-Anchoring pipeline under `MRPrompt/eval_MA/`.

```bash
cd MRPrompt/eval_MA
python src/get_response_api.py
python src/transform_format.py
python src/run_char_rm_api.py
python src/compute_score.py
```

For closed-source model settings, some tasks also provide:

```bash
cd MRPrompt/eval_MA
python src/get_response_api_LLM.py
```

Please refer to the corresponding `use.md` files in each subdirectory for task-specific commands and data preparation steps.

## Data Construction

The `MRPrompt/new_datasets/` directory contains scripts for constructing character profiles and distributing evaluation data. Representative commands include:

```bash
cd MRPrompt/new_datasets
python data_construction/get_constructed_profiles.py --input data/character/Un_constructed/character_profiles_{language}.json --output data/character/character_profiles_{language}.json --language {language}
python data_construction/distribute_data.py --model_generation {model_generation} --language {language}
```

Additional task-specific data transformation scripts are provided under:

- `MRPrompt/eval_MA/data_construction/`
- `MRPrompt/eval_ME/data_construction/`
- `MRPrompt/eval_MS/data_construction/`

## Notes

- The current release is organized around the `MRPrompt` pipeline.
- `config.json` files are local runtime configs and should be filled with your own API settings before running experiments.
- Generated outputs are written to the corresponding `results/` directories.

## Citation

If you use this repository, please cite:

```bibtex
@misc{wang2026memorydrivenroleplayingevaluationenhancement,
  title={Memory-Driven Role-Playing: Evaluation and Enhancement of Persona Knowledge Utilization in LLMs},
  author={Kai Wang and Haoyang You and Yang Zhang and Zhongjie Wang},
  year={2026},
  eprint={2603.19313},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2603.19313}
}
```
