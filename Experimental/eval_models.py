"""Benchmark models from the Hub or from checkpoints/. Finished models are skipped on a re-run.

python -m Experimental.eval_models --family Qwen
python -m Experimental.eval_models --models checkpoints/individual/1-Rq-only checkpoints/individual/0-DPO
"""
import argparse
import gc
import json
from pathlib import Path

import torch
from huggingface_hub import scan_cache_dir
from transformers import AutoModelForCausalLM, AutoTokenizer

from Benchmarking.benchmark import bench
from logger import logger

ROOT = Path(__file__).resolve().parents[1]
PATH_PROMPT_INSTRUCTION = ROOT / 'Stage_5_HiPO_1Pass/instructions/instruction_few_shot.txt'

# family -> (base model, fine-tuned models). The tokenizer always comes from the base model.
FAMILIES = {
    'Qwen': ('Qwen/Qwen2.5-7B-Instruct', [
        "Death-Raider/HiPO-Qwen2.5-Ra-only",
        "Death-Raider/HiPO-Qwen2.5-Mt-only",
        "Death-Raider/HiPO-Qwen2.5-Rq-only",
        "Death-Raider/HiPO-Qwen2.5-seq-0",
        "Death-Raider/HiPO-Qwen2.5-seq-1",
        "Death-Raider/HiPO-Qwen2.5-seq-2",
        "Death-Raider/HiPO-Qwen2.5-seq-3",
        "Death-Raider/HiPO-Qwen2.5-seq-4",
        "Death-Raider/DPO-Qwen",
        "Death-Raider/SFT-Qwen",
    ]),
    'Mistral': ('mistralai/Mistral-7B-Instruct-v0.3', [
        "Death-Raider/HiPO-Mistral-seq-0",
        "Death-Raider/HiPO-Mistral-seq-1",
        "Death-Raider/HiPO-Mistral-seq-2",
        "Death-Raider/HiPO-Mistral-seq-3",
        "Death-Raider/HiPO-Mistral-seq-4",
        "Death-Raider/HiPO-Mistral-Ra-only",
        "Death-Raider/HiPO-Mistral-Mt-only",
        "Death-Raider/HiPO-Mistral-Rq-only",
        "Death-Raider/SFT-Mistral",
        "Death-Raider/DPO-Mistral",
    ]),
    'Llama': ('meta-llama/Llama-3.1-8B-Instruct', [
        "Death-Raider/HiPO-Llama3.1-seq-0",
        "Death-Raider/HiPO-Llama3.1-seq-1",
        "Death-Raider/HiPO-Llama3.1-seq-2",
        "Death-Raider/HiPO-Llama3.1-eq-ind",
        "Death-Raider/HiPO-Llama3.1-Mt-bias-ind",
        "Death-Raider/HiPO-Llama3.1-Rq-bias-ind",
        "Death-Raider/HiPO-Llama3.1-Ra-only",
        "Death-Raider/HiPO-Llama3.1-Mt-only",
        "Death-Raider/HiPO-Llama3.1-Rq-only",
        "Death-Raider/DPO-Llama3.1",
    ]),
}


def delete_from_cache(model_name):
    """Delete only this model from the Hugging Face cache."""
    cache = scan_cache_dir()
    revisions = [rev.commit_hash for repo in cache.repos if repo.repo_id == model_name for rev in repo.revisions]
    if revisions:
        cache.delete_revisions(*revisions).execute()
        logger.info(f"Deleted {model_name} from the cache")


def evaluate_model(model_name, tokenizer_name, args):
    save_dir = Path(args.out) / model_name.replace('\\', '/').strip('/').replace('/', '_')
    if (save_dir / 'results.json').exists():
        logger.info(f"Skipping {model_name}: {save_dir / 'results.json'} exists")
        return
    logger.info(f"Evaluating {model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    except (OSError, ValueError):  # some repos ship weights only (e.g. allenai/Olmo-3-7B-Instruct-DPO)
        if not args.tokenizer:
            raise
        logger.info(f"{tokenizer_name} has no tokenizer; using {args.tokenizer}'s")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # float32 on CPU: most CPUs only emulate bfloat16 and run it far slower
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)

    # every model gets the same prompt, baselines included
    prompt_path = Path(args.prompt_file) if args.prompt_file else PATH_PROMPT_INSTRUCTION
    prompt_path = prompt_path if prompt_path.is_absolute() else ROOT / prompt_path
    prompt = None if args.zero_shot else prompt_path.read_text(encoding='utf-8').strip()
    results = bench(model, tokenizer, prompt_instruction=prompt, save_dir=save_dir, limit=args.limit,
                    batch_size=args.batch_size, use_judge=not args.no_judge,
                    max_new_tokens=args.max_new_tokens, chat=args.chat_template)
    (save_dir / 'results.json').write_text(json.dumps(results.to_dict()), encoding='utf-8')

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=FAMILIES, nargs="+", help="the base model and all its fine-tuned models")
    parser.add_argument("--models", nargs="+", default=[], help="Hub names or local checkpoint folders")
    parser.add_argument("--out", default=str(ROOT / "final_results"))
    parser.add_argument("--limit", type=int, default=500, help="questions per benchmark")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="generation length per answer")
    parser.add_argument("--zero-shot", action="store_true", help="use each benchmark's own prompt, not the few-shot one")
    parser.add_argument("--prompt-file", help="prompt template with {query}, relative to the repo "
                        "(default: the few-shot Rq/Mt/Ra prompt training uses)")
    parser.add_argument("--chat-template", action="store_true",
                        help="prompt as the user turn of each model's chat template (models trained with CHAT_TEMPLATE = 1)")
    parser.add_argument("--tokenizer", help="for --models repos that ship no tokenizer of their own")
    parser.add_argument("--no-judge", action="store_true", help="skip the GPT ratings")
    parser.add_argument("--delete-cache", action="store_true", help="delete each Hub model from the cache after use (with --family: not the base model)")
    args = parser.parse_args()
    if not args.family and not args.models:
        parser.error("give --family and/or --models")

    for family in args.family or []:
        base, models = FAMILIES[family]
        for name in [base, *models]:
            evaluate_model(name, base, args)
            if args.delete_cache and name != base:
                delete_from_cache(name)
    for name in args.models:
        evaluate_model(name, name, args)
        if args.delete_cache and not Path(name).exists():  # a Hub model, not a local folder
            delete_from_cache(name)
