from datasets import load_dataset

from Benchmarking.Math500_bench import MATH500, extract_boxed


class AIME24:
    name = "AIME-24"
    default_prompt = MATH500.default_prompt

    def __init__(self, split: str = "test"):
        self.ds = load_dataset("math-ai/aime24", split=split)

    def __iter__(self):
        for ex in self.ds:
            # 'solution' holds only the answer, as \boxed{204}
            yield {"question": ex["problem"], "answer": extract_boxed(ex["solution"])[-1]}


class Gaokao2023En:
    name = "Gaokao-2023-EN"
    default_prompt = MATH500.default_prompt

    def __init__(self, split: str = "train"):  # the dataset only has a train split
        self.ds = load_dataset("MARIO-Math-Reasoning/Gaokao2023-Math-En", split=split)

    def __iter__(self):
        for ex in self.ds:
            yield {"question": ex["question"], "answer": ex["answer"]}


class MinervaMath:
    name = "MinervaMath"
    default_prompt = MATH500.default_prompt

    def __init__(self, split: str = "test"):
        self.ds = load_dataset("math-ai/minervamath", split=split)

    def __iter__(self):
        for ex in self.ds:
            yield {"question": ex.get("problem", ex.get("question")), "answer": ex["answer"]}
