import re

from datasets import load_dataset

from Benchmarking.common import answer_section


class GSM8K:
    name = "GSM8K"
    default_prompt = (
        "Solve the following math problem step-by-step. "
        "Let's think step by step.\n\n"
        "Q: {query}\nA:"
    )

    def __init__(self, split: str = "test"):
        self.ds = load_dataset("openai/gsm8k", "main", split=split)

    def __iter__(self):
        for ex in self.ds:
            yield {"question": ex["question"], "answer": ex["answer"].split("####")[-1].strip()}


def last_number(text: str):
    """Last number in the text as a float: "$1,200." -> 1200.0"""
    numbers = re.findall(r"-?(?:\d[\d,]*)?\.?\d+", text.replace("\\,", "").replace("{,}", ","))
    return float(numbers[-1].replace(",", "")) if numbers else None


def score_number(pred_text: str, gold: str):
    pred = last_number(answer_section(pred_text))
    return {"pred_num": pred, "correct": pred is not None and abs(pred - last_number(gold)) < 1e-6}
