"""Re-grade benchmark answers with math_verify, more leniently than the eval's own exact match.

The eval's extractor misses answers given as "Ra: {2,3,5}", "Answer: 9" or \\dfrac{1}{e} for e^{-1}. Here each
answer offers a few candidate spans (its last \\boxed{}, its Ra: segment, an "Answer:" line, its last line), and it
counts as right if math_verify finds any of them equal to the gold answer, or (for a plain-number gold answer)
the number appears in the final span, within 1% when not whole. Validated against the Sonnet judge in
the analysis notebook (final_results/runpod/analysis.ipynb).

    python scripts/runpod/answer_check.py           # writes final_results/runpod/regraded.csv for every model
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "final_results" / "runpod"
OUT = EVALS / "regraded.csv"
MAX = 400  # characters per candidate span: keeps parsing fast


def short_name(folder):
    return (os.path.basename(folder).replace("Death-Raider_HiPO-v2-Olmo3-7B-", "")
            .replace("allenai_Olmo-3-7B-Instruct-", "AllenAI "))


def last_boxed(text):
    """The content of the last \\boxed{...}, braces balanced."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def candidates(text):
    text = text or ""
    out = []
    box = last_boxed(text)
    if box:
        out.append("$" + box + "$")
    if "Ra:" in text:
        out.append(text.rsplit("Ra:", 1)[1].strip()[:MAX])
    m = re.findall(r"(?im)^\s*(?:final answer|answer)\s*[:：]\s*(.+)$", text)
    if m:
        out.append(m[-1].strip()[:MAX])
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if lines:
        out.append(lines[-1].strip()[:MAX])
    seen, unique = set(), []
    for c in out:
        if c and c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def gold_parsed(gold, parse):
    g = str(gold).strip()
    return parse(g if g.startswith("$") else f"${g}$", parsing_timeout=None)


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def as_number(s):
    try:
        return float(str(s).replace(",", "").strip().strip("$").strip())
    except ValueError:
        return None


def number_in_final_span(gold, text):
    """A plain-number gold answer stated in a sentence ("pay $64 for 16 glasses", "about 0.528 years"): the gold
    number appears among the numbers of the final span (the Ra: segment, else the last line), within 1% when it
    is not a whole number."""
    g = as_number(gold)
    if g is None:
        return False
    text = text or ""
    span = text.rsplit("Ra:", 1)[1][:MAX] if "Ra:" in text else ([l for l in text.strip().splitlines() if l.strip()] or [""])[-1][:MAX]
    for n in NUM.findall(span):
        v = as_number(n.rstrip(".,"))
        if v is None:
            continue
        if v == g or (g != int(g) and abs(v - g) <= 0.01 * abs(g)) or (abs(g) >= 0.1 and round(v, 2) == g):
            return True
    return False


def check(gold, text):
    """True when some candidate span of the answer equals the gold answer."""
    from math_verify import parse, verify
    if number_in_final_span(gold, text):
        return True
    try:
        G = gold_parsed(gold, parse)
    except Exception:
        return False
    if not G:
        return False
    for c in candidates(text):
        for span in (c, f"${c}$") if "$" not in c else (c,):
            try:
                if verify(G, parse(span, parsing_timeout=None), timeout_seconds=None):
                    return True
            except Exception:
                pass
    return False


def regrade_all():
    rows = []
    files = sorted(glob.glob(str(EVALS / "eval*" / "pipeline" / "final_results" / "*" / "results.json")))
    for f in files:
        model = short_name(os.path.dirname(f))
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for i in tqdm(d["bench"], desc=model, leave=False):
            text = d["pred_text"][i] or ""
            rows.append({"model": model, "row": int(i), "bench": d["bench"][i],
                         "exact": str(d["correct"][i]) == "True",
                         "regraded": check(d["gold"][i], text), "chars": len(text)})
        tqdm.write(f"{model}: done")
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    import logging
    logging.disable(logging.WARNING)  # math_verify warns on every call with timeouts off
    df = regrade_all()
    print(df.groupby("model")[["exact", "regraded"]].mean().mul(100).round(1).to_string())
    print("wrote", OUT)
    sys.exit(0)
