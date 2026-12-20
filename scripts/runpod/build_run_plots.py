"""Build final_results/runpod/run_plots.ipynb: live plots of the RunPod OLMo-3 run. Re-run all cells to refresh."""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# HiPO-v2 on OLMo-3-7B: training plots (live)

`allenai/Olmo-3-7B-Instruct-SFT`, 1,995 training pairs, 399 held-out pairs, 5 epochs per stage, batch 4, β 0.2.
SFT and the sequential run (5 stages, one model) train on pod 1; the ablation (DPO on pod 2; Rq-only, Mt-only, Ra-only retrained on pod "ablation2"; each
from the SFT checkpoint) trains on pod 2 at the same time. Each stage stops once its held-out loss stops improving
and keeps its best epoch (ringed in the plots).

**Run all cells to refresh.** While the training pod is up, the first cell copies the latest histories and logs
from it over SSH (free, read-only); afterwards it uses the copies the watcher synced to `final_results/runpod/pipeline/`."""),
code("""import json, re, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from IPython.display import display

HERE = Path.cwd()
REPO = HERE.parents[1]
LIVE = HERE / "live"
# which pod trains which method: (pod name for launch.use_name, synced copy of its pipeline folder)
PODS = {"sft": ("", HERE / "pipeline"), "sequential": ("", HERE / "pipeline"),
        "individual": ("ablation2", HERE / "ablation2" / "pipeline")}  # retrain after pod 2 crashed
LOG2 = float(np.log(2))  # DPO loss before training: policy = reference
METHODS = {"sft": "sft_runner", "sequential": "sequential_runner", "individual": "ablation_runner"}

# thin marks, recessive grid, text in text colours; series in fixed categorical order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "lines.markersize": 5, "legend.frameon": False,
})"""),
md("""## Findings (run finished 20 Dec 2026)

**Training.** All 10 models are on the Hub (`Death-Raider/HiPO-v2-Olmo3-7B-*`). Each stage peaked at 116.5 GiB
of GPU memory once every independent stage ran in its own process (the H200's 140 GiB "in use" is PyTorch's
reserved pool, not a leak).
* Every preference stage drives its *training* loss to about 0 within 2-3 epochs while the held-out loss
  bottoms out at epoch 1-3 and then rises: the stages memorise the 2,000 pairs. Early stopping keeps the
  epoch before that (ringed below). Plain DPO is the exception: its held-out loss was still falling at epoch 5.
* The sequential stages end with a higher held-out loss (0.17 → 0.29) than the single-stage runs (DPO 0.069,
  Rq-only 0.12, Mt-only 0.10, Ra-only 0.14), since each stage starts from an already-sharpened model.
* Ra-only's kept model has a held-out **Rq** loss of 1.08, worse than an untrained model's 0.69: preferring better
  final answers alone pushed the query restatements the wrong way.
* Held-out loss does not predict benchmark accuracy (correlation -0.07 over the 9 preference models).

**Evaluation** (all 12 models, 430 questions each; full analysis in `analysis.ipynb`):
* HiPO sequential is our best (full-bias 45.4% re-graded vs our DPO 43.1%, our SFT 42.1%), a small gain that
  is not yet significant at this size (vs SFT p = 0.06; vs DPO p = 0.13). AllenAI's own DPO (50.1%) is still best.
* The sequential HiPO models stopped writing the Rq/Mt/Ra format (0% from stage 2) and write longer answers
  (median ~1,230 characters vs 866 for DPO), with 8-11% cut off at the token limit and more looping.
  Likely cause: the segment-label tokens are in no loss term (component 0 in `HiPO.encode`).
* Ra-only is the worst model (31.7%), significantly below our SFT. Rq-only and Mt-only match plain DPO.
* Our SFT step costs 6.8 points against AllenAI's SFT, more than any preference stage gains back.
* The eval's exact match undercounts by 7-14 points; use the re-graded or judge numbers."""),
md("## Fetch the latest data"),
code("""sys.path.insert(0, str(REPO / "scripts" / "runpod"))
import launch

def fetch_live(method):
    \"\"\"Copy this method's history and training log from its pod, if it is up, into live/. Returns the folder
    to read from: live/ (fresh from the pod) or the watcher's synced copy.\"\"\"
    name, synced = PODS[method]
    try:
        launch.use_name(name)
        if launch.STATE.exists():
            pod = launch.api("GET", f"/pods/{launch.state()['id']}")
            if pod["status"] == "RUNNING" and launch.ssh_target(pod):
                LIVE.mkdir(exist_ok=True)
                text = launch.ssh(pod, f"cat /workspace/MetaCognition/checkpoints/{method}/history.json 2>/dev/null", check=False)
                log = launch.ssh(pod, f"cat /workspace/pipeline/train_{METHODS[method]}.log 2>/dev/null", check=False)
                if text.strip():
                    (LIVE / f"history_{method}.json").write_text(text, encoding="utf-8")
                    (LIVE / f"train_{METHODS[method]}.log").write_text(log, encoding="utf-8")
                    return LIVE
    except (Exception, SystemExit) as error:
        print(f"{method}: live fetch failed: {error}")
    return synced

SRC, hist = {}, {}
for method in METHODS:
    SRC[method] = fetch_live(method)
    path = SRC[method] / f"history_{method}.json"
    if path.exists():
        hist[method] = json.loads(path.read_text(encoding="utf-8"))
    print(f"{method}: {'live from its pod' if SRC[method] == LIVE else SRC[method]}", "" if path.exists() else "(nothing yet)")
rows = [{"method": m, **{k: v for k, v in rec.items() if not isinstance(v, dict)},
         **{f"train_{k}": v for k, v in rec["component_losses"].items()},
         **{f"held_{k}": v for k, v in (rec.get("holdout_component_losses") or {}).items()}}
        for m, recs in hist.items() for rec in recs]
epochs = pd.DataFrame(rows)
epochs["kept"] = epochs["kept"].map(lambda v: v is True) if "kept" in epochs else False
epochs[["method", "stage", "name", "epoch", "lr", "loss", "holdout_loss", "kept", "peak_gpu_gib"]]"""),
md("""## Training vs held-out loss, per stage

One panel per stage, one point per epoch. Blue is the loss on the training pairs, orange on the 399 held-out pairs;
the ring marks the epoch the stage kept (lowest held-out loss).
When blue keeps falling while orange flattens or rises, the model is memorising the training pairs rather than
learning the preference. Dashed: log 2, the DPO loss before training (SFT's loss is in nats per token instead)."""),
code("""stages = epochs.drop_duplicates(["method", "stage"])[["method", "stage", "name"]].values.tolist()
cols = 5
fig, axes = plt.subplots(-(-len(stages) // cols), cols, figsize=(15, 3.1 * -(-len(stages) // cols)), squeeze=False)
for ax, (method, stage, name) in zip(axes.flat, stages):
    d = epochs[(epochs.method == method) & (epochs.stage == stage)]
    ax.plot(d.epoch, d.loss, color=BLUE, marker="o", label="training")
    ax.plot(d.epoch, d.holdout_loss, color=ORANGE, marker="o", label="held-out")
    k = d[d.kept]
    ax.plot(k.epoch, k.holdout_loss, linestyle="none", marker="o", markersize=13, markerfacecolor="none",
            markeredgecolor=TEXT, markeredgewidth=1.2, label="kept epoch")
    if method != "sft":
        ax.axhline(LOG2, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1)
    ax.set_title(f"{method}: {name}  (lr {d.lr.iloc[0]:g})", loc="left")
    ax.set_xlim(0.7, 5.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(bottom=0)
for ax in list(axes.flat)[len(stages):]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("epoch")
axes[0, 0].set_ylabel("loss")
axes[0, 0].legend(loc="upper right")
fig.tight_layout()"""),
md("""## Per-step training loss

From the progress bars in the training logs (the bar shows the latest step's loss). Thin line: every step;
thick line: mean of the last 50 steps. Epoch boundaries are the grey ticks."""),
code("""STEP = re.compile(r"(?P<stage>[\\w-]+) epoch (?P<e>\\d+)/(?P<E>\\d+):\\s+\\d+%\\|[^|]*\\|\\s*(?P<n>\\d+)/(?P<total>\\d+) .*loss=(?P<loss>[\\d.e-]+)\\]")

def step_losses(log_file):
    \"\"\"{stage: [(global step, loss)]}; a re-run stage keeps its last run.\"\"\"
    out = {}
    for line in Path(log_file).read_text(encoding="utf-8", errors="replace").replace("\\r", "\\n").splitlines():
        m = STEP.search(line)
        if not m or int(m["n"]) == 0:
            continue
        stage, e, n, total = m["stage"], int(m["e"]), int(m["n"]), int(m["total"])
        step = (e - 1) * total + n
        seen = out.setdefault(stage, {})
        if e == 1 and n == 1 and seen.get("max", 0) > 1:
            seen.clear()  # the stage started again
        seen.setdefault(step, float(m["loss"]))
        seen["max"] = max(seen.get("max", 0), step)
        seen["per_epoch"] = total
    return out

curves = {}
for method, runner in METHODS.items():
    path = SRC[method] / f"train_{runner}.log"
    if path.exists():
        for stage, seen in step_losses(path).items():
            curves[(method, stage)] = (seen.pop("per_epoch"), seen.pop("max"), pd.Series(seen).sort_index())

fig, axes = plt.subplots(-(-len(curves) // cols) or 1, cols, figsize=(15, 3.0 * (-(-len(curves) // cols) or 1)), squeeze=False)
for ax, ((method, stage), (per_epoch, _, s)) in zip(axes.flat, curves.items()):
    ax.plot(s.index, s.values, color=BLUE, alpha=0.25, linewidth=0.8)
    ax.plot(s.index, s.rolling(50, min_periods=10).mean(), color=BLUE, linewidth=2)
    for e in range(1, 5):
        ax.axvline(e * per_epoch, color="#cfcfcf", linewidth=0.8)
    if method != "sft":
        ax.axhline(LOG2, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1)
    ax.set_title(f"{method}: {stage}", loc="left")
    ax.set_ylim(bottom=0)
for ax in list(axes.flat)[len(curves):]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("step (4 pairs each)")
fig.tight_layout()"""),
md("""## Held-out loss per segment

The DPO loss of each segment on the held-out pairs, after each epoch, whatever its weight in the stage. In the
single-segment ablations, the trained segment should fall most; the others show how much it spills over.
SFT has no segment losses."""),
code("""seg = epochs[epochs.method != "sft"]
stages_seg = seg.drop_duplicates(["method", "stage"])[["method", "stage", "name"]].values.tolist()
if stages_seg:
    fig, axes = plt.subplots(-(-len(stages_seg) // cols), cols, figsize=(15, 3.1 * -(-len(stages_seg) // cols)),
                             squeeze=False, sharey=True)
    for ax, (method, stage, name) in zip(axes.flat, stages_seg):
        d = seg[(seg.method == method) & (seg.stage == stage)]
        for key, color in zip(("Rq", "Mt", "Ra", "full"), (BLUE, ORANGE, AQUA, YELLOW)):
            ax.plot(d.epoch, d[f"held_{key}"], color=color, marker="o", label=key)
        ax.axhline(LOG2, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1)
        ax.set_title(f"{method}: {name}", loc="left")
        ax.set_xlim(0.7, 5.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in list(axes.flat)[len(stages_seg):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    axes[0, 0].set_ylabel("held-out DPO loss")
    axes[0, 0].legend(ncol=4, loc="lower left", fontsize=8.5)
    fig.tight_layout()
else:
    print("no preference stage has finished an epoch yet")"""),
md("## Summary: the kept epoch of each finished stage (the latest epoch of a running one)"),
code("""last = epochs.sort_values("epoch").groupby(["method", "stage"]).tail(1)
last = epochs[epochs.kept] if epochs.kept.any() else last
last = pd.concat([last, epochs[~epochs.set_index(["method", "stage"]).index.isin(last.set_index(["method", "stage"]).index)]
                  .sort_values("epoch").groupby(["method", "stage"]).tail(1)])
cols_show = ["method", "name", "epoch", "kept", "lr", "loss", "holdout_loss", "held_Rq", "held_Mt", "held_Ra", "held_full", "peak_gpu_gib"]
last[[c for c in cols_show if c in last]].round({c: 4 for c in cols_show if c != "lr"}).reset_index(drop=True)"""),
md("""## Evaluation: each kept model's benchmark result

Re-graded accuracy (mean over GSM8K, MATH-500, Gaokao-2023-EN, MinervaMath, AIME-24) from `analysis.ipynb`
(run `scripts/runpod/answer_check.py`, then that notebook, to refresh `analysis_tables.csv`), joined to the epoch
each stage kept."""),
code("""tables = HERE / "analysis_tables.csv"
if tables.exists():
    ev = pd.read_csv(tables, index_col=0)
    NAME = {("individual", "DPO"): "our DPO", ("individual", "Rq-only"): "Rq-only", ("individual", "Mt-only"): "Mt-only",
            ("individual", "Ra-only"): "Ra-only", ("sequential", "Rq-bias"): "HiPO 1 Rq-bias", ("sequential", "Mt-bias"): "HiPO 2 Mt-bias",
            ("sequential", "Ra-bias"): "HiPO 3 Ra-bias", ("sequential", "full-bias"): "HiPO 4 full-bias",
            ("sequential", "balanced"): "HiPO 5 balanced", ("sft", "SFT"): "our SFT"}
    k = epochs[epochs.kept].copy()
    k["model"] = [NAME.get((m, n)) for m, n in zip(k.method, k.name)]
    joined = ev.join(k.set_index("model")[["epoch", "holdout_loss", "held_Rq", "held_Mt", "held_Ra", "held_full"]], how="left")
    # SFT has no segment losses, and its held-out loss is in nats per token, not a DPO loss
    joined.loc["our SFT", ["held_Rq", "held_Mt", "held_Ra", "held_full"]] = np.nan
    show = ["family", "epoch", "holdout_loss", "held_full", "acc GSM8K", "acc MATH-500", "acc Gaokao-2023-EN",
            "acc MinervaMath", "acc AIME-24", "acc mean", "mean judge", "median_chars", "rq_mt_ra_format", "cut_off"]
    display(joined[[c for c in show if c in joined]].round(3))

    order = list(ev.index)
    colors = {"AllenAI": TEXT2, "our baselines": BLUE, "single segment": ORANGE, "HiPO sequential": AQUA}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(order))[::-1]
    ax.barh(y, ev["acc mean"], height=0.62, color=[colors[f] for f in ev.family])
    for yi, v in zip(y, ev["acc mean"]):
        ax.text(v + 0.4, yi, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlabel("re-graded accuracy, mean over 5 benchmarks (%)")
    ax.set_title("Benchmark accuracy of every model", loc="left")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)
    fig.tight_layout()
else:
    print("no analysis_tables.csv yet: run analysis.ipynb first")"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
