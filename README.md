# HiPO: Hierarchical Preference Optimization

## Introduction

This repository contains the implementation for training language models using HiPO (Hierarchical Preference Optimization) format. HiPO enhances model responses by structuring outputs into three components:

1. **Refined Query (Rq)**: A clarified and improved version of the user's original query
2. **Meta Thinking (Mt)**: The model's reasoning process and approach to solving the problem
3. **Answer (Ra)**: The final response to the query

By training models with DPO on HiPO-formatted data, we encourage the model to not only provide accurate answers but also demonstrate transparent reasoning and query understanding.

## Setup

Python 3.10+ and a CUDA GPU.

```bash
export OPENAI_API_KEY=...   # only for the judge and for dataset creation
source env_config.sh        # sets HF_HOME and installs requirements.txt
```

Run everything from the repository root with `python -m`.

## Workflow

| Step | Command | Output |
|---|---|---|
| 1. Build the dataset (already in the repo) | `python -m semi_automated_dataset_creation.create_ds --limit 2500` | `semi_automated_dataset_creation/processed_decomposed_dataset.jsonl` |
| 2a. Train each weight setting from the base model | `python -m Stage_5_HiPO_1Pass.ablation_runner` | `checkpoints/individual/<n>-<stage>/` |
| 2b. Train one model through all stages | `python -m Stage_5_HiPO_1Pass.sequential_runner` | `checkpoints/sequential/<n>-<stage>/` |
| 2c. SFT baseline | `python -m Stage_5_HiPO_1Pass.sft_runner` | `checkpoints/sft/0-SFT/` |
| 3. Evaluate | `python -m Experimental.eval_models --models Qwen/Qwen2.5-7B-Instruct checkpoints/individual/*` | `final_results/<model>/` |

Each training run also writes its losses to `history.json`. Evaluation skips models that are already done.
`--family Qwen` evaluates the published models, `--no-judge` skips the GPT ratings.
`python -m Experimental.hyperband_optim` searches the weights and learning rate on GSM8K train questions.

## Configuration

`config.cfg` holds the model, sequence length, batch size, beta, precision, dataset size and seed.
The segment weights, learning rate and epochs are set per stage in the runner files.

`PARAM_DTYPE = float32` needs about 126 GB for a 7B model (weights, gradients, Adam state and the reference
model), `bfloat16` about 70 GB. With `bfloat16`, most updates at these learning rates are smaller than the
rounding step of the weights and are lost.

## Method

The prompt is `instructions/instruction_few_shot.txt` with the query filled in, in training and in evaluation.
The response is `Rq`, `Mt` and `Ra` on separate lines. The loss is a weighted sum of four DPO losses: one on the
log-probability of each segment and one on the full response.

Dataset rows have `query`, the original answers `output_a` (chosen) and `output_b` (rejected), and their
segments `Rq_a`, `Mt_a`, `Ra_a`, `Rq_b`, `Mt_b`, `Ra_b`.

## Project structure

| Path | Contents |
|---|---|
| `Stage_5_HiPO_1Pass/` | HiPO loss, trainer, runners, prompt templates, saved results |
| `Benchmarking/` | GSM8K, MATH-500, AIME-24, Gaokao-2023 and MinervaMath scoring, GPT judge |
| `semi_automated_dataset_creation/` | Dataset and the script that builds it |
| `Experimental/` | Evaluation, hyperparameter search, TRL-based DPO/SFT baselines (`Arjun_implementation/`) |
| `Legacy/` | Earlier approaches, not maintained |
| `tests/` | `python -m pytest tests` (CPU, about 2 minutes) |

## Paper

[arXiv:2604.20140](https://arxiv.org/abs/2604.20140)

## Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact: kachroo.darsh@gmail.com
