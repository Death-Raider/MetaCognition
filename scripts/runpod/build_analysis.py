"""Build final_results/runpod/analysis.ipynb: the analysis of every evaluated model's answers.

    python scripts/runpod/answer_check.py          # first: re-grade every answer (final_results/runpod/regraded.csv)
    python scripts/runpod/build_analysis.py final_results/runpod/analysis.ipynb
    jupyter nbconvert --to notebook --execute --inplace final_results/runpod/analysis.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
FINDINGS = (Path(__file__).with_name("analysis_findings.md").read_text(encoding="utf-8")
            if Path(__file__).with_name("analysis_findings.md").exists() else "_Findings are written after the first run._")

cells = [
md("""# HiPO-v2 on OLMo-3-7B: what the models' answers show

Twelve models, each answering the same 430 questions (100 each from GSM8K, MATH-500, Gaokao-2023-EN and
MinervaMath, and all 30 of AIME-24). Every model got the same structured few-shot prompt (Rq / Mt / Ra), in its chat
template, greedy decoding, up to 1,024 new tokens.

| Group | Models |
|---|---|
| AllenAI references | `Olmo-3-7B-Instruct-SFT` (our starting point), `Olmo-3-7B-Instruct-DPO` |
| Our baselines | our SFT on the 2,000 training pairs; plain DPO from it |
| Single-segment ablation | DPO on one segment only: Rq-only, Mt-only, Ra-only (each from our SFT) |
| HiPO sequential | one model trained through 5 stages: Rq-bias → Mt-bias → Ra-bias → full-bias → balanced |

**How answers are graded.** Three graders, from strict to lenient:
1. *exact*: the eval's own answer extraction and exact match (misses answers written as "Ra: {2,3,5}" or "Answer: 9");
2. *re-graded*: `scripts/runpod/answer_check.py`, math_verify over the answer's boxed / Ra / "Answer:" / last-line
   spans, plus a gold number stated in the final sentence; covers all 12 models;
3. *judge*: Claude Sonnet as a blind judge with the repo's GPT-4.1 rubric (`Benchmarking/instructions.txt`), 11
   metrics 0-10; an answer is right when its Final Answer Correctness is 5 or more. Covers the first 8 models
   (3,440 answers); the 4 models from the retrained ablation pod have not been judged.

Accuracy is the mean over the five benchmarks (each benchmark weighs the same; AIME has only 30 questions)."""),
md("## Key findings\n\n" + FINDINGS),
code("""import json, re, glob, os
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

HERE = Path.cwd()
pd.set_option("display.width", 220, "display.max_colwidth", 140)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
})

# display name, family; the order is the order of every table and chart
MODELS = {
    "AllenAI SFT": ("AllenAI SFT", "AllenAI"), "AllenAI DPO": ("AllenAI DPO", "AllenAI"),
    "sft-0-SFT": ("our SFT", "our baselines"), "individual-0-DPO": ("our DPO", "our baselines"),
    "individual-1-Rq-only": ("Rq-only", "single segment"), "individual-2-Mt-only": ("Mt-only", "single segment"),
    "individual-3-Ra-only": ("Ra-only", "single segment"),
    "sequential-0-Rq-bias": ("HiPO 1 Rq-bias", "HiPO sequential"), "sequential-1-Mt-bias": ("HiPO 2 Mt-bias", "HiPO sequential"),
    "sequential-2-Ra-bias": ("HiPO 3 Ra-bias", "HiPO sequential"), "sequential-3-full-bias": ("HiPO 4 full-bias", "HiPO sequential"),
    "sequential-4-balanced": ("HiPO 5 balanced", "HiPO sequential"),
}
ORDER = [v[0] for v in MODELS.values()]
FAMILY = {v[0]: v[1] for v in MODELS.values()}
FAM_COLOR = {"AllenAI": TEXT2, "our baselines": BLUE, "single segment": ORANGE, "HiPO sequential": AQUA}
BENCHES = ["GSM8K", "MATH-500", "Gaokao-2023-EN", "MinervaMath", "AIME-24"]

def short(folder):
    return (os.path.basename(folder).replace("Death-Raider_HiPO-v2-Olmo3-7B-", "")
            .replace("allenai_Olmo-3-7B-Instruct-", "AllenAI "))

# every answer of every model
rows = []
for f in sorted(glob.glob(str(HERE / "eval*" / "pipeline" / "final_results" / "*" / "results.json"))):
    key = short(os.path.dirname(f))
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    for i in d["bench"]:
        rows.append({"model": MODELS[key][0], "row": int(i), "bench": d["bench"][i], "question": d["question"][i],
                     "gold": d["gold"][i], "text": d["pred_text"][i] or "", "exact": str(d["correct"][i]) == "True"})
ans = pd.DataFrame(rows)
reg = pd.read_csv(HERE / "regraded.csv")
reg["model"] = reg.model.map(lambda k: MODELS[k][0])
ans = ans.merge(reg[["model", "row", "bench", "regraded"]], on=["model", "row", "bench"])
judged = pd.read_csv(HERE / "judge" / "judged_all.csv")
judged["model"] = judged.model.map(lambda k: MODELS[k][0])
METRICS = ["Logical Flow", "Structural Organization", "Consistency", "Factual Correctness", "Domain Knowledge Application",
           "Reasoning Validity", "Final Answer Correctness", "Strategy Usefulness", "Progress Toward Solution",
           "Partial Success Recognition", "Error Robustness"]
ans = ans.merge(judged[["model", "row", "bench", "judge_correct", "verbosity", "final_comment", *METRICS]],
                on=["model", "row", "bench"], how="left")
ans["model"] = pd.Categorical(ans.model, ORDER, ordered=True)
print(ans.groupby("model", observed=True).size().to_string())
print("judged answers:", ans.judge_correct.notna().sum())"""),

md("""## 1. Can the re-grader stand in for the judge?

The judge read 3,440 answers; the re-grader reads all 5,160. Where both graded an answer, they agree on most; the
re-grader is the stricter of the two: it rarely passes an answer the judge failed, and misses some answers the judge
passed (answers stated in words, partly right answers the judge gave 5 or more). So re-graded accuracy is a slightly
low but consistent score for every model, and the ranking is what matters."""),
code("""both = ans[ans.judge_correct.notna()].copy()
both["judge_correct"] = both.judge_correct.astype(bool)
print(f"agreement: {(both.regraded == both.judge_correct).mean():.1%} of {len(both)} answers")
display(pd.crosstab(both.regraded.rename("re-graded right"), both.judge_correct.rename("judge right")))
agree = both.groupby("bench").apply(lambda g: (g.regraded == g.judge_correct).mean(), include_groups=False)
display(agree.rename("agreement").map("{:.1%}".format).to_frame().T)

def macro(df, col):
    return df.groupby(["model", "bench"], observed=True)[col].mean().groupby("model", observed=True).mean() * 100

graders = pd.DataFrame({"exact": macro(ans, "exact"), "re-graded": macro(ans, "regraded"),
                        "judge": macro(both, "judge_correct")}).loc[ORDER]
print("rank correlation, re-graded vs judge (8 judged models):",
      round(graders.dropna()[["re-graded", "judge"]].rank().corr().iloc[0, 1], 3))

fig, ax = plt.subplots(figsize=(10, 4.6))
y = np.arange(len(ORDER))[::-1]
for col, color, marker in (("exact", TEXT2, "o"), ("re-graded", BLUE, "o"), ("judge", ORANGE, "D")):
    ax.scatter(graders[col], y, color=color, marker=marker, s=46, zorder=3, label=col, edgecolor="white", linewidth=1.5)
for yi, (_, r) in zip(y, graders.iterrows()):
    lo, hi = np.nanmin(r.values), np.nanmax(r.values)
    ax.plot([lo, hi], [yi, yi], color="#cfcfcf", linewidth=1.2, zorder=1)
ax.set_yticks(y, ORDER)
ax.set_xlabel("accuracy, mean over 5 benchmarks (%)")
ax.set_title("The same answers under three graders", loc="left")
ax.legend(loc="lower right", ncol=3, bbox_to_anchor=(1, 1.0))
ax.grid(axis="y", visible=False)
fig.tight_layout()
graders.round(1)"""),

md("""## 2. Accuracy of all 12 models

Re-graded accuracy per benchmark, and the five-benchmark mean with a 95% bootstrap interval (questions resampled
within each benchmark). Overlapping intervals here are not the right test for two models, since both answered the
same questions: section 3 pairs them question by question."""),
code("""acc = (ans.pivot_table(index="model", columns="bench", values="regraded", aggfunc="mean", observed=True) * 100)[BENCHES]
acc["mean"] = acc.mean(axis=1)
rng = np.random.default_rng(0)
boot = {m: [] for m in ORDER}
groups = {(m, b): g.regraded.to_numpy() for (m, b), g in ans.groupby(["model", "bench"], observed=True)}
for _ in range(2000):
    idx = {b: rng.integers(0, len(groups[(ORDER[0], b)]), len(groups[(ORDER[0], b)])) for b in BENCHES}
    for m in ORDER:
        boot[m].append(np.mean([groups[(m, b)][idx[b]].mean() for b in BENCHES]) * 100)
acc["ci_lo"] = [np.percentile(boot[m], 2.5) for m in acc.index]
acc["ci_hi"] = [np.percentile(boot[m], 97.5) for m in acc.index]
display(acc.round(1))

fig, ax = plt.subplots(figsize=(10, 4.8))
y = np.arange(len(ORDER))[::-1]
for yi, m in zip(y, ORDER):
    c = FAM_COLOR[FAMILY[m]]
    ax.barh(yi, acc.loc[m, "mean"], height=0.62, color=c)
    ax.plot([acc.loc[m, "ci_lo"], acc.loc[m, "ci_hi"]], [yi, yi], color=TEXT, linewidth=1.1)
    ax.text(acc.loc[m, "ci_hi"] + 0.6, yi, f"{acc.loc[m, 'mean']:.1f}", va="center", fontsize=9, color=TEXT)
ax.axvline(acc.loc["our SFT", "mean"], color=TEXT2, linestyle=(0, (4, 3)), linewidth=1)
ax.text(acc.loc["our SFT", "mean"], len(ORDER) - 0.35, " our SFT", color=TEXT2, fontsize=8.5)
ax.set_yticks(y, ORDER)
ax.set_xlabel("re-graded accuracy, mean over 5 benchmarks (%), with 95% interval")
ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAM_COLOR.values()]
ax.legend(handles, FAM_COLOR.keys(), loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)
ax.set_title("Accuracy, all 12 models", loc="left")
fig.tight_layout()

fig, ax = plt.subplots(figsize=(10, 4.8))
im = ax.imshow(acc[BENCHES].to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(BENCHES)), BENCHES)
ax.set_yticks(range(len(ORDER)), ORDER)
ax.grid(False)
for i, m in enumerate(ORDER):
    for j, b in enumerate(BENCHES):
        v = acc.loc[m, b]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 60 else TEXT)
ax.set_title("Re-graded accuracy per benchmark (%)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout()"""),

md("""## 3. Paired comparisons: does a model beat our SFT, or our DPO?

Each pair of models answered the same 430 questions. *gained*: questions this model gets right and the reference
gets wrong; *lost*: the reverse. The exact two-sided sign test (McNemar) on those two counts gives p. A model that only
reshuffles which questions it gets right has gained ≈ lost."""),
code("""def paired(m, ref, col="regraded"):
    a = ans[ans.model == m].set_index(["bench", "row"])[col]
    b = ans[ans.model == ref].set_index(["bench", "row"])[col]
    gained, lost = int((a & ~b).sum()), int((~a & b).sum())
    n, k = gained + lost, min(gained, lost)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return gained, lost, p

tab = []
for m in ORDER:
    row = {"model": m}
    for ref in ("our SFT", "our DPO"):
        if m != ref:
            g, l, p = paired(m, ref)
            row[f"vs {ref}: gained"], row[f"vs {ref}: lost"], row[f"vs {ref}: p"] = g, l, round(p, 3)
    tab.append(row)
paired_tab = pd.DataFrame(tab).set_index("model")
display(paired_tab.style.format(precision=3, na_rep="").map(
    lambda v: "font-weight: bold" if isinstance(v, float) and v < 0.05 else "", subset=[c for c in paired_tab if c.endswith(": p")]))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, ref in zip(axes, ("our SFT", "our DPO")):
    d = paired_tab[[f"vs {ref}: gained", f"vs {ref}: lost"]].dropna()
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.iloc[:, 0], height=0.62, color=AQUA, label="gained")
    ax.barh(y, -d.iloc[:, 1], height=0.62, color=ORANGE, label="lost")
    for yi, (g, l) in zip(y, d.to_numpy()):
        ax.text(g + 1, yi, f"+{g:.0f}", va="center", fontsize=8.5)
        ax.text(-l - 1, yi, f"-{l:.0f}", va="center", ha="right", fontsize=8.5)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set_yticks(y, d.index)
    ax.set_title(f"Questions gained and lost against {ref}", loc="left")
    ax.set_xlabel("questions")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-130, 130)
axes[0].legend(loc="lower left", fontsize=8.5)
fig.tight_layout()"""),

md("""## 4. The single-segment ablation: which segment's preference matters?

Rq-only, Mt-only and Ra-only each train DPO on one segment of the response, from our SFT, and keep the epoch with
the lowest held-out loss. The table adds what the training logs say about each kept model: its held-out DPO loss
on each segment (log 2 = 0.693 is "no preference learned"), and its final training loss."""),
code("""hist = {}
for method, path in (("sft", HERE / "pipeline" / "history_sft.json"), ("sequential", HERE / "pipeline" / "history_sequential.json"),
                     ("individual", HERE / "ablation2" / "pipeline" / "history_individual.json")):
    if path.exists():
        hist[method] = json.loads(path.read_text(encoding="utf-8"))
NAME = {("individual", "DPO"): "our DPO", ("individual", "Rq-only"): "Rq-only", ("individual", "Mt-only"): "Mt-only",
        ("individual", "Ra-only"): "Ra-only", ("sequential", "Rq-bias"): "HiPO 1 Rq-bias", ("sequential", "Mt-bias"): "HiPO 2 Mt-bias",
        ("sequential", "Ra-bias"): "HiPO 3 Ra-bias", ("sequential", "full-bias"): "HiPO 4 full-bias",
        ("sequential", "balanced"): "HiPO 5 balanced"}
kept = []
for method, recs in hist.items():
    for r in recs:
        if r.get("kept") is True and (method, r["name"]) in NAME:
            last = max((x for x in recs if x["name"] == r["name"]), key=lambda x: x["epoch"])
            kept.append({"model": NAME[(method, r["name"])], "kept epoch": r["epoch"], "of": last["epoch"],
                         "held-out loss": r["holdout_loss"], "final train loss": last["loss"],
                         **{f"held {k}": v for k, v in (r.get("holdout_component_losses") or {}).items()}})
kept = pd.DataFrame(kept).set_index("model")
kept["accuracy"] = acc["mean"].reindex(kept.index)
display(kept.round(3))

ab = ["our SFT", "our DPO", "Rq-only", "Mt-only", "Ra-only"]
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(len(BENCHES))
w = 0.16
for k, (m, c) in enumerate(zip(ab, (TEXT2, BLUE, ORANGE, AQUA, YELLOW))):
    ax.bar(x + (k - 2) * w, acc.loc[m, BENCHES], width=w - 0.02, color=c, label=m)
ax.set_xticks(x, BENCHES)
ax.set_ylabel("re-graded accuracy (%)")
ax.legend(ncol=5, loc="upper right", fontsize=8.5)
ax.set_title("Single-segment ablation, per benchmark", loc="left")
ax.grid(axis="x", visible=False)
fig.tight_layout()

pref = kept.dropna(subset=["accuracy"])
fig, ax = plt.subplots(figsize=(7, 4.4))
for m, r in pref.iterrows():
    ax.scatter(r["held full"], r["accuracy"], color=FAM_COLOR[FAMILY[m]], s=60, edgecolor="white", linewidth=1.5, zorder=3)
    off = {"HiPO 3 Ra-bias": (5, -11), "HiPO 5 balanced": (-6, 6)}.get(m, (5, 3))
    ax.annotate(m, (r["held full"], r["accuracy"]), xytext=off, textcoords="offset points", fontsize=8.5,
                ha="right" if off[0] < 0 else "left")
ax.set_xlabel("held-out DPO loss on the full response, kept epoch")
ax.set_ylabel("re-graded accuracy (%)")
ax.set_title("Does a better held-out preference loss mean more right answers?", loc="left")
fig.tight_layout()
print("correlation:", round(pref[["held full", "accuracy"]].corr().iloc[0, 1], 3))"""),

md("""## 5. The HiPO sequential run, stage by stage

One model, five stages, each starting from the previous stage's kept epoch. Our SFT is the stage-0 point."""),
code("""seq = ["our SFT", "HiPO 1 Rq-bias", "HiPO 2 Mt-bias", "HiPO 3 Ra-bias", "HiPO 4 full-bias", "HiPO 5 balanced"]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(seq))
for b, c in zip(BENCHES, (BLUE, ORANGE, AQUA, YELLOW, "#ee7fac")):
    ax.plot(x, acc.loc[seq, b], color=c, marker="o", linewidth=1.6, label=b)
ax.plot(x, acc.loc[seq, "mean"], color=TEXT, marker="o", linewidth=2.6, label="mean")
for xi, v in zip(x, acc.loc[seq, "mean"]):
    ax.text(xi, v + 2, f"{v:.1f}", ha="center", fontsize=8.5)
ax.axhline(acc.loc["our DPO", "mean"], color=BLUE, linestyle=(0, (4, 3)), linewidth=1)
ax.text(len(seq) - 1, acc.loc["our DPO", "mean"] - 4, "our DPO mean", color=BLUE, fontsize=8.5, ha="right")
ax.set_xticks(x, ["our SFT", "1 Rq-bias", "2 Mt-bias", "3 Ra-bias", "4 full-bias", "5 balanced"])
ax.set_title("HiPO sequential: re-graded accuracy after each stage", loc="left", pad=28)
ax.set_ylabel("re-graded accuracy (%)")
ax.legend(ncol=6, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.13))
ax.grid(axis="x", visible=False)
fig.tight_layout()
display(paired_tab.loc[seq[1:], ["vs our SFT: gained", "vs our SFT: lost", "vs our SFT: p"]])"""),

md("""## 6. The answers themselves: length, structure, unfinished answers

Measured on every answer of all 12 models, no grader involved.
* *chars*: answer length. Generation stops at 1,024 tokens (about 3,000-4,000 characters).
* *has Rq / Mt / Ra*: the answer uses that segment marker (the prompt asks for all three, in order).
* *Rq+Mt+Ra format*: the answer uses all three segment markers.
* *cut off*: an estimate of answers stopped by the 1,024-token limit: 2,500+ characters and the text ends mid-sentence
  (not on `. ! ? } ] ) $ *`). Nearly every answer that long ends that way, and none of the models reaches 2,500
  characters on a finished short answer.
* *looping*: some line of 20+ characters appears 3 or more times."""),
code("""def segments(t):
    out = {}
    for s in ("Rq", "Mt", "Ra"):
        out[f"has {s}"] = bool(re.search(rf"(^|\\n)\\s*\\**{s}\\**\\s*:", t))
    parts = re.split(r"(?:^|\\n)\\s*\\**(Rq|Mt|Ra)\\**\\s*:", t)
    lens = {"Rq": 0, "Mt": 0, "Ra": 0}
    for name, body in zip(parts[1::2], parts[2::2]):
        lens[name] += len(body)
    out.update({f"{k} chars": v for k, v in lens.items()})
    return out

def looping(t):
    lines = [l.strip() for l in t.splitlines() if len(l.strip()) >= 20]
    return bool(lines) and pd.Series(lines).value_counts().iloc[0] >= 3

seg = pd.DataFrame([segments(t) for t in ans.text])
ans = pd.concat([ans.drop(columns=[c for c in seg if c in ans]), seg], axis=1)
ans["chars"] = ans.text.str.len()
ans["format"] = ans["has Rq"] & ans["has Mt"] & ans["has Ra"]
ans["cut off"] = (ans.text.str.len() >= 2500) & ~ans.text.str.rstrip().str[-1:].isin(list(".!?}])$*"))
ans["looping"] = ans.text.map(looping)
form = ans.groupby("model", observed=True).agg(
    median_chars=("chars", "median"), has_Rq=("has Rq", "mean"), has_Mt=("has Mt", "mean"), has_Ra=("has Ra", "mean"),
    rq_mt_ra_format=("format", "mean"), cut_off=("cut off", "mean"), looping=("looping", "mean"), accuracy_all_430=("regraded", "mean"))
form[["has_Rq", "has_Mt", "has_Ra", "rq_mt_ra_format", "cut_off", "looping", "accuracy_all_430"]] *= 100
display(form.round(1))

fig, ax = plt.subplots(figsize=(10, 4.8))
data = [ans.loc[ans.model == m, "chars"].to_numpy() for m in ORDER][::-1]
bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                medianprops={"color": TEXT, "linewidth": 1.6}, whiskerprops={"color": TEXT2}, capprops={"color": TEXT2})
for patch, m in zip(bp["boxes"], ORDER[::-1]):
    patch.set_facecolor(FAM_COLOR[FAMILY[m]]); patch.set_alpha(0.85); patch.set_edgecolor("white")
ax.set_yticks(range(1, len(ORDER) + 1), ORDER[::-1])
ax.set_xlabel("answer length (characters); box = middle half, line = median, whiskers = 1.5 IQR")
ax.set_title("How long the answers are", loc="left")
ax.grid(axis="y", visible=False)
fig.tight_layout()

segmed = ans.groupby("model", observed=True)[["Rq chars", "Mt chars", "Ra chars"]].median().loc[ORDER]
fig, ax = plt.subplots(figsize=(10, 4.8))
y = np.arange(len(ORDER))[::-1]
left = np.zeros(len(ORDER))
for col, c in zip(segmed, (BLUE, ORANGE, AQUA)):
    ax.barh(y, segmed[col], left=left, height=0.62, color=c, label=col.split()[0], edgecolor="white", linewidth=2)
    left += segmed[col].to_numpy()
ax.set_yticks(y, ORDER)
for yi, m in zip(y, ORDER):
    if segmed.loc[m].sum() == 0:
        ax.text(10, yi, "writes no segment markers (free-form answer)", va="center", fontsize=8.5, color=TEXT2)
    elif m == "HiPO 1 Rq-bias":
        ax.text(segmed.loc[m].sum() + 10, yi, "Rq: line, then free-form (no Mt / Ra markers)", va="center", fontsize=8.5, color=TEXT2)
ax.set_xlabel("median characters per segment")
ax.set_title("Where the length goes: Rq, Mt and Ra segments", loc="left")
ax.legend(ncol=3, loc="lower right")
ax.grid(axis="y", visible=False)
fig.tight_layout()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for ax, col, title in zip(axes, ("rq_mt_ra_format", "cut_off", "looping"),
                          ("Answers in the Rq/Mt/Ra format (%)", "Answers cut off at the token limit (%, est.)", "Answers that loop (%)")):
    v = form.loc[ORDER, col]
    ax.barh(y, v, height=0.62, color=[FAM_COLOR[FAMILY[m]] for m in ORDER])
    for yi, val in zip(y, v):
        ax.text(val + 0.3, yi, f"{val:.1f}", va="center", fontsize=8.5)
    ax.set_yticks(y, ORDER)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
fig.tight_layout()"""),
code("""# accuracy against length: do long answers fail more?
ans["length bin"] = pd.qcut(ans.chars, 5, labels=["shortest 20%", "2nd", "3rd", "4th", "longest 20%"])
lb = ans.pivot_table(index="model", columns="length bin", values="regraded", aggfunc="mean", observed=True) * 100
share = ans.pivot_table(index="model", columns="length bin", values="row", aggfunc="count", observed=True)
share = share.div(share.sum(axis=1), axis=0) * 100
display(Markdown("**Re-graded accuracy (%) by answer length quintile** (quintiles over all answers of all models)"))
display(lb.round(1))
display(Markdown("**Share of each model's answers in each length quintile (%)**"))
display(share.round(1))"""),

md("""## 7. What the judge saw (8 judged models)

The judge scored 11 metrics, 0-10, on every answer of the 8 models from the first eval pod. Scores on right and
wrong answers are shown apart: a model's average mostly tracks its accuracy, the split shows *how* it reasons."""),
code("""J = ans[ans.judge_correct.notna()].copy()
J["judge_correct"] = J.judge_correct.astype(bool)
jm = [m for m in ORDER if m in set(J.model)]
rub = J.groupby("model", observed=True)[METRICS].mean().loc[jm]
fig, ax = plt.subplots(figsize=(12, 4.2))
im = ax.imshow(rub.to_numpy(), cmap="Blues", vmin=4, vmax=9, aspect="auto")
ax.set_xticks(range(len(METRICS)), [m.replace(" ", "\\n", 1) for m in METRICS], fontsize=8.5)
ax.set_yticks(range(len(jm)), jm)
ax.grid(False)
for i in range(len(jm)):
    for j in range(len(METRICS)):
        v = rub.iloc[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="white" if v > 7.2 else TEXT)
ax.set_title("Judge rubric, mean score per metric (0-10)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.025)
fig.tight_layout()

ex = [m for m in METRICS if m != "Final Answer Correctness"]
split = pd.DataFrame({"right answers": J[J.judge_correct].groupby("model", observed=True)[ex].mean().mean(axis=1),
                      "wrong answers": J[~J.judge_correct].groupby("model", observed=True)[ex].mean().mean(axis=1)}).loc[jm]
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
y = np.arange(len(jm))[::-1]
for ax, col in zip(axes, split):
    ax.barh(y, split[col], height=0.62, color=[FAM_COLOR[FAMILY[m]] for m in jm])
    for yi, v in zip(y, split[col]):
        ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y, jm)
    ax.set_title(f"Rubric mean (excluding final answer) on {col}", loc="left")
    ax.set_xlim(0, 10.5)
    ax.grid(axis="y", visible=False)
fig.tight_layout()

verb = pd.crosstab(J.model, J.verbosity, normalize="index").loc[jm, ["short", "adequate", "long"]] * 100
display(Markdown("**Judge's verbosity verdict (% of answers)**"))
display(verb.round(1))"""),
code("""# failure modes on wrong answers, by keywords in the judge's one-line comment (a rough tag, one comment can carry several)
TAGS = {
    "cut off / unfinished": r"truncat|cut off|cuts off|incomplete|never (?:finish|complet|reach)|unfinished|runs out",
    "invented or unjustified step": r"invent|fabricat|unjustif|unsupported|without (?:derivation|justification)|assert|baseless|made.up",
    "calculation slip": r"arithmetic|calculation|computational|miscalcul|algebra(?:ic)? (?:error|slip)|sign error",
    "misread the question": r"misread|misinterpret|misunderst|wrong quantity|answers? (?:a )?different",
    "looping / repetition": r"repeat|loop|repetit",
    "wrong formula or concept": r"wrong formula|incorrect formula|wrong (?:law|model|concept)|misappl|conceptual",
}
wrong = J[~J.judge_correct]
fm = pd.DataFrame({t: wrong.groupby("model", observed=True).final_comment.apply(lambda s: s.str.contains(p, case=False, regex=True).mean() * 100)
                   for t, p in TAGS.items()}).loc[jm]
fm.insert(0, "wrong answers", wrong.groupby("model", observed=True).size().loc[jm])
display(Markdown("**Failure modes among wrong answers (% of that model's wrong answers)**"))
display(fm.round(1))
fig, ax = plt.subplots(figsize=(11, 4.2))
vals = fm[list(TAGS)].to_numpy()
im = ax.imshow(vals, cmap="Oranges", vmin=0, vmax=max(30, vals.max()), aspect="auto")
ax.set_xticks(range(len(TAGS)), [t.replace(" / ", " /" + chr(10)).replace(" or ", " or" + chr(10)) for t in TAGS], fontsize=8.5)
ax.set_yticks(range(len(jm)), jm)
ax.grid(False)
for i in range(len(jm)):
    for j in range(len(TAGS)):
        ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if vals[i, j] > 20 else TEXT)
ax.set_title("Failure modes among wrong answers (% of that model's wrong answers), from the judge's comments", loc="left")
fig.colorbar(im, ax=ax, fraction=0.025)
fig.tight_layout()"""),

md("""## 8. Which questions do the models share?

For each pair of models, the share of questions where they agree (both right or both wrong). Then the questions
only the preference-trained models solve, and the questions every model fails."""),
code("""wide = ans.pivot_table(index=["bench", "row"], columns="model", values="regraded", aggfunc="first", observed=True)[ORDER]
agree = pd.DataFrame({a: {b: (wide[a] == wide[b]).mean() * 100 for b in ORDER} for a in ORDER}).loc[ORDER, ORDER]
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(agree.to_numpy(), cmap="Blues", vmin=60, vmax=100)
ax.set_xticks(range(len(ORDER)), ORDER, rotation=60, ha="right", fontsize=8.5)
ax.set_yticks(range(len(ORDER)), ORDER, fontsize=8.5)
ax.grid(False)
for i in range(len(ORDER)):
    for j in range(len(ORDER)):
        if i != j:
            v = agree.iloc[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 85 else TEXT)
ax.set_title("Questions on which two models agree (%)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout()

solved = wide.sum(axis=1)
print("questions every model fails:", int((solved == 0).sum()), " every model solves:", int((solved == len(ORDER)).sum()),
      " of", len(wide))
hipo = [m for m in ORDER if m.startswith("HiPO")]
only_hipo = wide[wide[hipo].all(axis=1) & ~wide["our DPO"] & ~wide["our SFT"]]
only_dpo = wide[wide["our DPO"] & ~wide[hipo].any(axis=1)]
print("solved by every HiPO stage but neither our SFT nor our DPO:", len(only_hipo))
print("solved by our DPO but by no HiPO stage:", len(only_dpo))"""),

md("""## 9. One question, twelve answers

A MATH-500 question that splits the models; the final span of each answer (its Ra segment, or its last line)."""),
code("""def final_span(t, n=220):
    s = t.rsplit("Ra:", 1)[1] if "Ra:" in t else ([l for l in t.strip().splitlines() if l.strip()] or [""])[-1]
    return " ".join(s.split())[:n]

pick = wide.loc["MATH-500"]
pick = pick[(pick.sum(axis=1) >= 5) & (pick.sum(axis=1) <= 7)].index[0]
q = ans[(ans.bench == "MATH-500") & (ans.row == pick)].set_index("model").loc[ORDER]
display(Markdown(f"**Question:** {q.question.iloc[0]}\\n\\n**Gold:** `{q.gold.iloc[0]}`"))
display(pd.DataFrame({"right": q.regraded.map({True: "yes", False: "no"}), "chars": q.text.str.len(),
                      "final span": q.text.map(final_span)}))"""),
code("""# examples: answers the judge marked wrong, side by side for our DPO and HiPO full-bias, same question
both_wrong = wide[~wide["our DPO"] & ~wide["HiPO 4 full-bias"]].index
shown = 0
for bench, row in both_wrong:
    if bench in ("AIME-24",):
        continue
    sub = ans[(ans.bench == bench) & (ans.row == row) & ans.model.isin(["our DPO", "HiPO 4 full-bias"])].set_index("model")
    if sub.final_comment.isna().any():
        continue
    display(Markdown(f"**{bench} #{row}**: {sub.question.iloc[0][:300]}  \\n*gold* `{sub.gold.iloc[0]}`"))
    display(sub.loc[["our DPO", "HiPO 4 full-bias"], ["chars", "final_comment"]])
    shown += 1
    if shown == 4:
        break"""),
md("## 10. Tables for the paper\n\nAll numbers in one place; `final_results/runpod/analysis_tables.csv` gets the same table."),
code("""paper = pd.DataFrame({"family": [FAMILY[m] for m in ORDER]}, index=ORDER)
paper = paper.join(acc[BENCHES + ["mean"]].add_prefix("acc ")).join(graders[["exact", "judge"]].add_prefix("mean "))
paper = paper.join(form[["median_chars", "rq_mt_ra_format", "cut_off", "looping"]])
paper = paper.join(J.groupby("model", observed=True)[METRICS].mean().mean(axis=1).rename("judge rubric mean"))
paper.round(2).to_csv(HERE / "analysis_tables.csv")
paper.round(1)"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
