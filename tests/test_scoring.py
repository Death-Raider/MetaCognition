import json

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from Benchmarking.common import answer_is_final, answer_section, evaluate
from Benchmarking.GSM8K_bench import score_number
from Benchmarking.Math500_bench import extract_boxed, same_answer, score_math
from semi_automated_dataset_creation.latex_repair import escape_latex, repair_latex


@pytest.mark.parametrize("text, gold, correct", [
    ("Rq: x\nMt: 3 + 4\nRa: $1,200.", "1200", True),
    ("Ra: 180", "180", True),
    ("Ra: 180. Rq: Rephrase: what is 5 + 5?\nMt: add\nRa: 10", "180", True),   # repeated block
    ("Ra: 70  (Note: the answer is not 40.)", "70", True),
    ("The total is 18.\n\nQuestion: What is 2 + 2?\nRa: 4", "18", True),        # invented question
    ("Ra: 17", "18", False),
    ("", "18", False),
    ("No idea", "18", False),
])
def test_score_number(text, gold, correct):
    assert score_number(text, gold)["correct"] is correct


@pytest.mark.parametrize("pred, gold, same", [
    (r"\frac{1}{2}", "0.5", True),
    (r"\dfrac{3}{4}", r"\frac34", True),
    (r"3\sqrt{13}", r"3 \sqrt{13}", True),
    (r"\left( 3, \frac{\pi}{2} \right)", r"(3,\frac{\pi}{2})", True),
    (r"\text{Evelyn}", "evelyn", True),
    ("90^\\circ", "90", True),
    ("1,000", "1000", True),
    ("(1,200)", "1200", False),
    ("7", "9", False),
    ("__import__('os').getcwd()", "9", False),
    ("9**9**9**9", "9", False),
])
def test_same_answer(pred, gold, same):
    assert same_answer(pred, gold) is same


def test_score_math():
    assert extract_boxed(r"\boxed{\frac{1}{\sqrt{2}}}") == [r"\frac{1}{\sqrt{2}}"]
    assert score_math(r"So we get $\boxed{\frac{1}{2}}$.", r"\frac{1}{2}")["correct"]
    assert score_math("Mt: add\nRa: The answer is $x = 5$.", "5")["correct"]
    # a digit that merely appears in the working is not a partial match
    assert not score_math("Mt: 4 + 9 = 13\nRa: 13", "9")["partial_correct"]


def test_answer_section_without_ra_keeps_the_text():
    assert answer_section("It is 5.") == "It is 5."


def test_latex_survives_json():
    raw = r'{"Mt_a": "angle $\theta$ and \frac{1}{2}\nthen \\beta \u00e9\ttab"}'
    broken = json.loads(raw)["Mt_a"]
    assert "\x0c" in broken
    fixed = "angle $\\theta$ and \\frac{1}{2}\nthen \\beta é"
    assert json.loads(escape_latex(raw))["Mt_a"].startswith(fixed)
    assert repair_latex(broken).startswith(fixed)
    assert repair_latex("a line\nnu and\tcolumn") == "a line\nnu and\tcolumn"


def test_evaluate_runs_with_a_partial_last_batch():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()

    class Data(list):
        name, default_prompt = "data", "Q: {query}\nA:"

    data = Data({"question": f"{{{i}}} + 1?", "answer": str(i)} for i in range(5))
    results = evaluate(model, tokenizer, data, score_number, batch_size=2, max_new_tokens=4)
    assert [r["gold"] for r in results] == ["0", "1", "2", "3", "4"]
    assert all(r["bench"] == "data" and not r["pred_text"].startswith("Q:") for r in results)


COMPLETIONS = [
    "Rq: Find x.\nMt: Step 1: 2x = 6.\nRa: x = 3\n\nNow follow the same structure.\nRa: 7",
    "Rq: Sum.\nMt: 9 * 2 = 18\nRa: $18  (Note: per day)\nAnswer: 18\nAnswer: 18",
    "Rq: Q\nRa:\n  42\nQuestion: next one\nRa: 1",
    "To solve this, 16 - 7 = 9 eggs. 9 * 2 = 18 dollars.\nThe answer is 18.\nThe answer is 18.",
    "Rq: a\nMt: b\nRa: \\frac{1}{2} Rq: again\nMt: c",
]


@pytest.mark.parametrize("full", COMPLETIONS)
def test_stopping_never_changes_the_scored_answer(full):
    """Wherever generation would stop, the text so far gives the same answer as the full completion."""
    stops = [end for end in range(len(full) + 1) if answer_is_final(full[:end])]
    for end in stops:
        assert answer_section(full[:end]) == answer_section(full)
    if "Ra" in full or "Question:" in full or "Now follow" in full:
        assert stops, "should stop before the end"
