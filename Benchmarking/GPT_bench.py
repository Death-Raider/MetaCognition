import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from logger import logger
from openai_client import OpenAIClient

PATH_INSTRUCTIONS = Path(__file__).with_name("instructions.txt")


def judge(results: list[dict], model="gpt-4.1", max_workers=10) -> list[dict]:
    """Add the judge's ratings to each result. Keeps the order, and keeps failed entries
    (with judge_failed=True) so that every model is averaged over the same questions."""
    client = OpenAIClient(model=model)
    instructions = PATH_INSTRUCTIONS.read_text(encoding="utf-8")

    def rate(entry):
        messages = [
            {"role": "system", "content": "You are a cognitive decomposition engine."},
            {"role": "user", "content": f"{instructions}\n\nHere is the input:\n{json.dumps(entry, indent=2)}"},
        ]
        try:
            ratings = json.loads(client.chat(messages))
            # entry last: the judge must not overwrite the gold answer or the prediction
            return {**ratings, **entry, "judge_failed": False}
        except Exception as e:
            logger.error(f"Judge failed on {entry['bench']} question {entry['question'][:60]!r}: {e}")
            return {**entry, "judge_failed": True}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(tqdm(executor.map(rate, results), total=len(results), desc=f"Judging with {model}"))
