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
| 3. Evaluate | `python -m Experimental.eval_models --chat-template --models allenai/Olmo-3-7B-Instruct-SFT checkpoints/individual/*` | `final_results/<model>/` |

Each training run also writes its losses to `history.json`, including the loss on `HOLDOUT` pairs it never trains on:
if the training loss keeps falling while the held-out loss rises, the model is memorising the training pairs.
Evaluation skips models that are already done, and stops each answer once the line after `Ra:` is complete,
since nothing after it is scored (`--max-new-tokens` caps the length, default 1024).
`--family Qwen` evaluates the published models, `--no-judge` skips the GPT ratings.
`python -m Experimental.hyperband_optim` searches the weights and learning rate on GSM8K train questions.

## Configuration

`config.cfg` holds the model, sequence length, batch size, beta, precision, dataset size, held-out size and seed.
The rows are shuffled with `SEED`, then the first `DATA_LIMIT` are trained on and the next `HOLDOUT` held out, so the training set is the same either way.
On a CPU, the maths runs in float32: most CPUs only emulate bfloat16 and run it far slower.
The segment weights, learning rate and epochs are set per stage in the runner files.

`PARAM_DTYPE = float32` needs about 126 GB for a 7B model (weights, gradients, Adam state and the reference
model), `bfloat16` about 70 GB. With `bfloat16`, most updates at these learning rates are smaller than the
rounding step of the weights and are lost.

## Method

The prompt is `instructions/instruction_few_shot.txt` with the query filled in, in training and in evaluation.
With `CHAT_TEMPLATE = 1` (set for the chat-tuned `allenai/Olmo-3-7B-Instruct-SFT`) it goes in as the user turn of the
model's chat template and the response as the assistant turn, exactly as the model was fine-tuned; evaluate such
models with `--chat-template`. Runs start from the SFT checkpoint, so AllenAI's own DPO model from the same
checkpoint (`allenai/Olmo-3-7B-Instruct-DPO`) is a direct baseline.
The response is written `Rq: ...`, `Mt: ...` and `Ra: ...` on separate lines, the format the few-shot prompt asks for. The loss is a weighted sum of four DPO losses: one on the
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
