import json
from pathlib import Path

import pandas as pd

from Benchmarking.additional_bench import AIME24, Gaokao2023En, MinervaMath
from Benchmarking.common import evaluate
from Benchmarking.GPT_bench import judge
from Benchmarking.GSM8K_bench import GSM8K, score_number
from Benchmarking.Math500_bench import MATH500, score_math
from logger import logger

# benchmark class -> scorer
BENCHMARKS = {
    GSM8K: score_number,
    MATH500: score_math,
    AIME24: score_math,
    Gaokao2023En: score_math,
    MinervaMath: score_math,
}


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def bench(model, tokenizer, prompt_instruction: str = None, save_dir=None, limit=500, batch_size=20,
          datasets=None, use_judge=True, max_new_tokens=1024, chat=False) -> pd.DataFrame:
    """Evaluate a model on every benchmark, then rate the answers with the judge.

    prompt_instruction: template with {query}; None uses each benchmark's zero-shot prompt.
                        Use the same one for all the models you compare.
    save_dir: raw answers are written here before the judge runs, so a judge failure loses nothing.
    datasets: benchmark instances; default is the test split of every benchmark.
    chat: put the prompt in the model's chat template (as in training with CHAT_TEMPLATE = 1).
    """
    datasets = datasets or [benchmark() for benchmark in BENCHMARKS]
    was_training = model.training
    model.eval()
    try:
        results = []
        for dataset in datasets:
            results += evaluate(model, tokenizer, dataset, BENCHMARKS[type(dataset)],
                                prompt=prompt_instruction, limit=limit, batch_size=batch_size,
                                max_new_tokens=max_new_tokens, chat=chat)
    finally:
        model.train(was_training)

    if save_dir is not None:
        _write_jsonl(Path(save_dir) / "answers.jsonl", results)
    if use_judge:
        results = judge(results)
        if save_dir is not None:
            _write_jsonl(Path(save_dir) / "judged.jsonl", results)

    results = pd.DataFrame(results)
    summary = results.groupby("bench")["correct"].agg(["mean", "count"])
    if "Final Answer Correctness" in results:
        summary["judge"] = results.groupby("bench")["Final Answer Correctness"].mean()
        summary["judge_failed"] = results.groupby("bench")["judge_failed"].sum()
    logger.info(f"Accuracy:\n{summary}")
    return results
