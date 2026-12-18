"""Rewrite a preference dataset into Rq/Mt/Ra segments with an LLM. Resumable: run it again to
fill in whatever failed. Usage: python -m semi_automated_dataset_creation.create_ds --limit 2500"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from logger import logger
from openai_client import OpenAIClient
from semi_automated_dataset_creation.latex_repair import escape_latex

HERE = Path(__file__).resolve().parent
PATH_INSTRUCTIONS = HERE / "instructions.txt"
PATH_OUTPUT = HERE / "processed_decomposed_dataset.jsonl"
SEGMENTS = ["Rq_a", "Mt_a", "Ra_a", "Rq_b", "Mt_b", "Ra_b"]


def decompose(client, instructions, entry):
    reply = client.chat([
        {"role": "system", "content": "You are a cognitive decomposition engine."},
        {"role": "user", "content": f"{instructions}\n\nHere is the input:\n{json.dumps(entry, indent=2)}"},
    ])
    segments = json.loads(escape_latex(reply))
    missing = [key for key in SEGMENTS if not str(segments.get(key) or "").strip()]
    if missing:
        raise ValueError(f"reply is missing {missing}")
    return {key: segments[key] for key in SEGMENTS} | entry


def run(dataset="prhegde/preference-data-math-stack-exchange", section="train", limit=2500,
        max_workers=4, model="gpt-4.1", output=PATH_OUTPUT):
    client = OpenAIClient(model=model)
    instructions = PATH_INSTRUCTIONS.read_text(encoding="utf-8")

    output = Path(output)
    done = set()
    if output.exists():
        with open(output, encoding="utf-8") as f:
            done = {json.loads(line)["query"] for line in f}

    rows = load_dataset(dataset, split=section)
    rows = rows.select(range(min(limit, len(rows))))
    entries = [{"query": x["question"], "output_a": x["chosen"], "output_b": x["rejected"]} for x in rows]
    todo = [entry for entry in entries if entry["query"] not in done]
    logger.info(f"{len(entries) - len(todo)} of {len(entries)} entries already done")

    failed = 0
    with open(output, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers) as executor:
        futures = [executor.submit(decompose, client, instructions, entry) for entry in todo]
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                f.write(json.dumps(future.result()) + "\n")
                f.flush()
            except Exception as e:  # not written, so the next run tries it again
                failed += 1
                logger.error(f"Entry failed: {e}")
    logger.info(f"Finished: {len(todo) - failed} added, {failed} failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="prhegde/preference-data-math-stack-exchange")
    parser.add_argument("--section", default="train")
    parser.add_argument("--limit", type=int, default=2500)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--model", default="gpt-4.1")
    run(**vars(parser.parse_args()))
