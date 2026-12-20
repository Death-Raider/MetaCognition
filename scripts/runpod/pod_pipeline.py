"""Run the whole experiment on one GPU pod: train, upload, evaluate. Resumable.

python -u scripts/runpod/pod_pipeline.py --hf-prefix Death-Raider/HiPO-v2-Olmo3-7B

1. Trains the runners in RUNNERS order (each saves checkpoints/<method>/<n>-<stage>/).
2. A background thread uploads every finished checkpoint to the Hugging Face Hub as it appears (CPU and
   network only, so it runs while the GPU trains the next stage), then deletes the local copy to save disk.
3. Evaluates the base model and every uploaded model from the Hub, one at a time.
4. Writes status.json throughout and DONE at the end, which the local watchdog waits for.

Needs HF_TOKEN with write access in the environment.
"""
import argparse
import json
import re
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ConfigSchema import ConfigSchema  # noqa: E402

CONFIG = ConfigSchema()
CONFIG.from_file(ROOT / "config.cfg")  # the model and prompt format training uses; evaluation follows them
CHECKPOINTS = ROOT / "checkpoints"
WORK = Path(os.environ.get("PIPELINE_DIR", "/workspace/pipeline"))
# cheapest and most important first: if the budget runs out, the core comparison is done
RUNNERS = [("sft_runner", "sft"), ("sequential_runner", "sequential"), ("ablation_runner", "individual")]
STAGE_COUNTS = {"sft": 1, "sequential": 5, "individual": 4}

status_lock = threading.Lock()


def update_status(**fields):
    with status_lock:
        path = WORK / "status.json"
        status = json.loads(path.read_text()) if path.exists() else {}
        status.update(fields, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        tmp = path.with_suffix(".tmp")  # then rename: a reader (the watcher's tar) never sees a half-written file
        tmp.write_text(json.dumps(status, indent=2))
        os.replace(tmp, path)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(WORK / "pipeline.log", "a") as f:
        f.write(line + "\n")


def saved_stage_dirs():
    """Stage folders with a save in them, finished or still settling: tokenizer files are written last."""
    for method in STAGE_COUNTS:
        for folder in sorted((CHECKPOINTS / method).glob("*-*")):
            if folder.is_dir() and (folder / "tokenizer_config.json").exists():
                yield method, folder


def finished_stage_dirs():
    """Saved stage folders that have not changed for a minute, so safe to upload."""
    for method, folder in saved_stage_dirs():
        if time.time() - max(p.stat().st_mtime for p in folder.iterdir()) > 60:
            yield method, folder


def stage_names(runner):
    """The "<n>-<name>" folder names of a runner's stages, read from its STAGES list."""
    text = (ROOT / "Stage_5_HiPO_1Pass" / f"{runner}.py").read_text(encoding="utf-8")
    return [f"{i}-{name}" for i, name in enumerate(re.findall(r'Stage\(\s*"([^"]+)"', text))]


def uploaded():
    path = WORK / "uploaded.json"
    return json.loads(path.read_text()) if path.exists() else {}


MAX_TRIES = 3  # per checkpoint; e.g. a full storage quota fails every time, so give up and keep it on disk


def uploader(api, prefix, private, stop, keep_local):
    """Upload each finished checkpoint and record it; delete the local copy unless keep_local.

    A checkpoint that fails MAX_TRIES times stays on disk (and is evaluated from there), so a blocked
    upload never holds up the run."""
    failures = {}
    while True:
        done = uploaded()
        for method, folder in finished_stage_dirs():
            key = f"{method}/{folder.name}"
            if key in done:
                if not keep_local:  # re-saved after a restart: the Hub already has this stage
                    shutil.rmtree(folder)
                continue
            if failures.get(key, 0) >= MAX_TRIES:
                continue
            repo = f"{prefix}-{method}-{folder.name}"
            try:
                log(f"uploading {key} -> {repo}")
                api.create_repo(repo, private=private, exist_ok=True)
                api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=f"{key} (HiPO rerun)")
                done[key] = repo
                (WORK / "uploaded.json").write_text(json.dumps(done, indent=2))
                if not keep_local:
                    shutil.rmtree(folder)
                log(f"uploaded {key}" + ("" if keep_local else " and deleted the local copy"))
                update_status(uploaded=len(done))
            except Exception as error:  # keep the folder; try again next round, up to MAX_TRIES
                failures[key] = failures.get(key, 0) + 1
                log(f"upload of {key} failed ({failures[key]}/{MAX_TRIES}): {error!r}")
                if failures[key] >= MAX_TRIES:
                    update_status(upload_failed=sorted(k for k, n in failures.items() if n >= MAX_TRIES))
        pending = [f"{m}/{f.name}" for m, f in saved_stage_dirs()
                   if f"{m}/{f.name}" not in uploaded() and failures.get(f"{m}/{f.name}", 0) < MAX_TRIES]
        if stop.is_set() and not pending:
            return
        time.sleep(30)


def run(cmd, logfile, env=None):
    with open(logfile, "a") as out:
        return subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                              env={**os.environ, **(env or {})}).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-prefix", required=True, help="e.g. Death-Raider/HiPO-v2-Olmo3-7B")
    parser.add_argument("--public", action="store_true", help="make the model repos public (default private)")
    parser.add_argument("--base-model", default=CONFIG.model_name, help="the model training starts from")
    parser.add_argument("--baselines", nargs="*", default=["allenai/Olmo-3-7B-Instruct-DPO"],
                        help="other models to evaluate alongside, e.g. the base model's own DPO release")
    parser.add_argument("--eval-limit", type=int, default=100, help="questions per benchmark")
    # OLMo-3 has no grouped KV heads: ~0.5 MB of cache per token, so 32 x ~1.4k tokens needs ~24 GB beside the
    # 15 GB of weights. Use a 48 GB card (A40 / RTX A6000) for the eval pod.
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--keep-local", action="store_true", help="keep checkpoints on disk after uploading")
    parser.add_argument("--no-upload", action="store_true", help="keep checkpoints on disk only")
    parser.add_argument("--runners", help="comma-separated methods to train, e.g. individual (default: all)")
    parser.add_argument("--only", help="eval: just these models, comma-separated repo suffixes after --hf-prefix "
                        "(e.g. individual-1-Rq-only), without the base model and baselines (already scored)")
    parser.add_argument("--eval-prompt", help="eval: 'zero-shot' (each benchmark's own prompt) or a prompt file "
                        "relative to the repo, e.g. Stage_5_HiPO_1Pass/instructions/instruction.txt (default: few-shot)")
    parser.add_argument("--phase", choices=["all", "train", "eval"], default="all",
                        help="train: train and upload, then DONE (for a big GPU); "
                             "eval: evaluate the base model and every uploaded model from the Hub (for a small GPU)")
    args = parser.parse_args()
    if args.phase == "eval":
        if args.only:
            args.skip_reference = True  # the base model stays the tokenizer fallback
            # a name with "/" is a full Hub repo (a baseline); otherwise a suffix after --hf-prefix
            return evaluate(args, [s if "/" in s else f"{args.hf_prefix}-{s}" for s in args.only.split(",")])
        return evaluate(args, hub_models(args.hf_prefix))
    if args.phase == "train" and args.no_upload:
        parser.error("--phase train uploads the models for the eval pod; drop --no-upload")
    WORK.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    log(f"start; Hub user {api.whoami()['name']}")
    update_status(phase="training", hf_prefix=args.hf_prefix, error=None)  # an old run's error is not ours
    errors = []

    stop = threading.Event()
    upload_thread = threading.Thread(target=uploader, daemon=True,
                                     args=(api, args.hf_prefix, not args.public, stop, args.keep_local))
    if not args.no_upload:
        upload_thread.start()

    wanted = set(args.runners.split(",")) if args.runners else {m for _, m in RUNNERS}
    unknown = wanted - {m for _, m in RUNNERS}
    if unknown:
        parser.error(f"unknown --runners {sorted(unknown)}")
    for runner, method in RUNNERS:
        if method not in wanted:
            continue
        done = [k for k in uploaded() if k.startswith(f"{method}/")]
        on_disk = list((CHECKPOINTS / method).glob("*-*"))
        if len(done) + len(on_disk) >= STAGE_COUNTS[method]:
            log(f"{runner}: already trained, skipping")
            continue
        log(f"{runner}: training")
        update_status(phase="training", runner=runner)
        # stages of this runner already on the Hub (from a pod that stopped) are not trained again,
        # (the sequential run resumes from the last finished stage's checkpoint, with a fresh optimizer)
        # ... and nor are stages saved here but not uploaded yet (a pipeline restarted between save and upload)
        saved = {f.name for f in on_disk if (f / "tokenizer_config.json").exists()}
        finished = sorted({k.split("/", 1)[1] for k in done} | saved)
        # independent stages each run in a fresh process: swapping in a new model inside one process left
        # the old one's optimizer on the GPU (the Mt-only OOM of 2026-12-20). The sequential run keeps one
        # model throughout, so it stays a single process.
        names = stage_names(runner)
        batches = ([[n] for n in names if n not in finished] if method != "sequential" else [None])
        for only in batches:
            skip = finished if only is None else [n for n in names if n not in only]
            code = run([sys.executable, "-u", "-m", f"Stage_5_HiPO_1Pass.{runner}"], WORK / f"train_{runner}.log",
                       env={"HIPO_SKIP_STAGES": ",".join(skip)})
            log(f"{runner}{'' if only is None else ' ' + only[0]}: exit {code}")
            history = CHECKPOINTS / method / "history.json"
            if history.exists():
                shutil.copy(history, WORK / f"history_{method}.json")
            if code != 0:
                errors.append(f"{runner}{'' if only is None else ' ' + only[0]} exited {code}")
                update_status(error="; ".join(errors))
                break
            if only is not None:
                finished.append(only[0])

    log("training done; waiting for uploads")
    update_status(phase="uploading")
    stop.set()
    if upload_thread.is_alive():
        upload_thread.join(timeout=3600)  # never wait more than an hour of GPU time on uploads
    if upload_thread.is_alive():
        log("uploads still running after an hour; " + ("stopping anyway" if args.phase == "train" else "evaluating anyway"))
    if args.phase == "train":
        missing = [f"{m}/{f.name}" for m, f in saved_stage_dirs() if f"{m}/{f.name}" not in uploaded()]
        if missing:
            log(f"NOT on the Hub, so the eval pod will not see them (still on the volume): {missing}")
        update_status(phase="failed" if errors else "trained", not_uploaded=missing)
        (WORK / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        return

    # local copies first (no download), then the uploaded ones that were deleted locally
    local = {f"{m}/{f.name}": str(f) for m, f in finished_stage_dirs()}
    hub = {k: repo for k, repo in uploaded().items() if k not in local}
    evaluate(args, [path for _, path in sorted(local.items())] + [repo for _, repo in sorted(hub.items())])


def hub_models(prefix):
    """Every uploaded model repo, found on the Hub (an eval pod has no uploaded.json of its own)."""
    owner, name = prefix.split("/")
    repos = sorted(m.id for m in HfApi().list_models(author=owner, search=name) if m.id.startswith(prefix + "-"))
    if not repos:
        sys.exit(f"no {prefix}-* models on the Hub")
    return repos


def evaluate(args, models):
    WORK.mkdir(parents=True, exist_ok=True)
    models = ([] if getattr(args, "skip_reference", False) else [args.base_model, *args.baselines]) + models
    log(f"evaluating {len(models)} models" + (" in the chat template" if CONFIG.chat_template else "")
        + f", prompt: {args.eval_prompt or 'few-shot'}")
    update_status(phase="evaluating", models=len(models))
    code = run([sys.executable, "-u", "-m", "Experimental.eval_models", "--models", *models,
                "--out", str(WORK / "final_results"), "--limit", str(args.eval_limit),
                "--batch-size", str(args.eval_batch_size), "--no-judge", "--delete-cache",
                "--tokenizer", args.base_model, *(["--chat-template"] if CONFIG.chat_template else []),
                *(["--zero-shot"] if args.eval_prompt == "zero-shot" else
                  ["--prompt-file", args.eval_prompt] if args.eval_prompt else [])],
               WORK / "eval.log")
    log(f"evaluation exit {code}")
    update_status(phase="done", eval_exit=code)
    (WORK / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
