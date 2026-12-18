import re

import sympy as sp
from datasets import load_dataset

from Benchmarking.common import answer_section


class MATH500:
    name = "MATH-500"
    default_prompt = (
        "Solve the following problem step by step. "
        "Give the final answer wrapped as \\boxed{{...}}.\n\n"
        "Problem: {query}\nAnswer:"
    )

    def __init__(self, split: str = "test"):
        self.ds = load_dataset("HuggingFaceH4/MATH-500", split=split)

    def __iter__(self):
        for ex in self.ds:
            yield {"question": ex["problem"], "answer": ex["answer"]}


def extract_boxed(text: str) -> list[str]:
    """Contents of every \\boxed{...}, with any depth of nested braces."""
    found = []
    for match in re.finditer(r'\\boxed\s*\{', text):
        depth, start = 1, match.end()
        for i in range(start, len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                found.append(text[start:i])
                break
    return found


def extract_candidates(text: str) -> tuple[list[str], str]:
    """Possible final answers, the most likely one last, and how they were found."""
    section = answer_section(text)
    boxed = extract_boxed(section) or extract_boxed(text)
    if boxed:
        return boxed, "boxed"
    if not section:
        return [], "none"
    line = section.splitlines()[-1].strip()
    in_math = [a or b for a, b in re.findall(r'\$([^$]+)\$|\\\((.+?)\\\)', line)]
    stated = re.search(r'.*\b(?:is|are|equals)\b\s*:?\s*(.+)$', line)
    candidates = [line] + (in_math or ([stated.group(1)] if stated else []))
    # "x = 5" also counts as "5"
    if '=' in candidates[-1]:
        candidates.append(candidates[-1].rsplit('=', 1)[1])
    return candidates, "last_line"


def normalize(answer: str) -> str:
    s = answer.strip()
    boxed = extract_boxed(s)
    s = boxed[-1] if boxed else s
    s = re.sub(r'\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\[dt]frac', r'\\frac', s)
    s = re.sub(r'\\frac\s*(\d)\s*(\d)', r'\\frac{\1}{\2}', s)
    s = re.sub(r'\\(?:left|right)(?![a-zA-Z])|\\[!,;: ]|\^\s*\{?\\circ\}?|\\[$%]|[$%]', '', s)
    s = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s) if not re.search(r'[(\[{]', s) else s
    s = re.sub(r'\s+', '', s).rstrip('.')
    return s.lower() if re.fullmatch(r'[A-Za-z]+', s) else s


def to_number(s: str):
    """Evaluate a normalized numeric answer, or None if it isn't plain arithmetic."""
    s = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', s)
    s = re.sub(r'\\sqrt(\d)', r'sqrt(\1)', s)
    s = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'((\1)/(\2))', s)
    s = s.replace(r'\pi', 'pi').replace(r'\cdot', '*').replace(r'\times', '*')
    s = re.sub(r'\^\{([^{}]+)\}', r'^(\1)', s).replace('^', '**')
    s = re.sub(r'(?<=[\d)])(?=sqrt|pi|\()', '*', s)
    # sympify evaluates its input, so only let short, plain arithmetic through
    if len(s) > 80 or s.count('**') > 1 or re.search(r'\*\*\(?\d{3}', s):
        return None
    if not re.fullmatch(r'(?:sqrt|pi|[\d.+\-*/() ])+', s):
        return None
    try:
        return float(sp.N(sp.sympify(s)))
    except Exception:
        return None


def same_answer(pred: str, gold: str) -> bool:
    pred, gold = normalize(pred), normalize(gold)
    if not pred:
        return False
    if pred == gold:
        return True
    a, b = to_number(pred), to_number(gold)
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))


def score_math(pred_text: str, gold: str):
    candidates, method = extract_candidates(pred_text)
    return {
        "pred_raw": candidates,
        "extract_method": method,
        "correct": bool(candidates) and same_answer(candidates[-1], gold),
        "partial_correct": any(same_answer(c, gold) for c in candidates),
    }
