"""Run the whole experiment on one GPU pod: train, upload, evaluate. Resumable.

python -u scripts/runpod/pod_pipeline.py --hf-prefix Death-Raider/HiPO-v2-Qwen2.5-7B

1. Trains the runners in RUNNERS order (each saves checkpoints/<method>/<n>-<stage>/).
2. A background thread uploads every finished checkpoint to the Hugging Face Hub as it appears (CPU and
   network only, so it runs while the GPU trains the next stage), then deletes the local copy to save disk.
3. Evaluates the base model and every uploaded model from the Hub, one at a time.
4. Writes status.json throughout and DONE at the end, which the local watchdog waits for.

Needs HF_TOKEN with write access in the environment.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
WORK = Path(os.environ.get("PIPELINE_DIR", "/workspace/pipeline"))
# cheapest and most important first: if the budget runs out, the core comparison is done
RUNNERS = [("sft_runner", "sft"), ("sequential_runner", "sequential"), ("ablation_runner", "individual")]
STAGE_COUNTS = {"sft": 1, "sequential": 5, "individual": 8}

status_lock = threading.Lock()


def update_status(**fields):
    with status_lock:
        path = WORK / "status.json"
        status = json.loads(path.read_text()) if path.exists() else {}
        status.update(fields, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        path.write_text(json.dumps(status, indent=2))


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(WORK / "pipeline.log", "a") as f:
        f.write(line + "\n")


def finished_stage_dirs():
    """Stage folders whose save has finished: tokenizer files are written last, then nothing changes."""
    for method in STAGE_COUNTS:
        for folder in sorted((CHECKPOINTS / method).glob("*-*")):
            if folder.is_dir() and (folder / "tokenizer_config.json").exists() \
                    and time.time() - max(p.stat().st_mtime for p in folder.iterdir()) > 60:
                yield method, folder


def uploaded():
    path = WORK / "uploaded.json"
    return json.loads(path.read_text()) if path.exists() else {}


def uploader(api, prefix, private, stop):
    """Upload each finished checkpoint, record it, delete the local copy. Retries on failure."""
    while True:
        done = uploaded()
        for method, folder in finished_stage_dirs():
            key = f"{method}/{folder.name}"
            if key in done:  # re-saved after a restart: the Hub already has this stage
                shutil.rmtree(folder)
                continue
            repo = f"{prefix}-{method}-{folder.name}"
            try:
                log(f"uploading {key} -> {repo}")
                api.create_repo(repo, private=private, exist_ok=True)
                api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=f"{key} (HiPO rerun)")
                done[key] = repo
                (WORK / "uploaded.json").write_text(json.dumps(done, indent=2))
                shutil.rmtree(folder)
                log(f"uploaded and deleted {key}")
                update_status(uploaded=len(done))
            except Exception as error:  # keep the folder and try again next round
                log(f"upload of {key} failed, will retry: {error!r}")
        if stop.is_set() and not any(f"{m}/{f.name}" not in uploaded() for m, f in finished_stage_dirs()):
            return
        time.sleep(30)


def run(cmd, logfile):
    with open(logfile, "a") as out:
        return subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-prefix", required=True, help="e.g. Death-Raider/HiPO-v2-Qwen2.5-7B")
    parser.add_argument("--public", action="store_true", help="make the model repos public (default private)")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--eval-limit", type=int, default=100, help="questions per benchmark")
    parser.add_argument("--eval-batch-size", type=int, default=50)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    log(f"start; Hub user {api.whoami()['name']}")
    update_status(phase="training", hf_prefix=args.hf_prefix)

    stop = threading.Event()
    upload_thread = threading.Thread(target=uploader, args=(api, args.hf_prefix, not args.public, stop), daemon=True)
    upload_thread.start()

    for runner, method in RUNNERS:
        done = [k for k in uploaded() if k.startswith(f"{method}/")]
        on_disk = list((CHECKPOINTS / method).glob("*-*"))
        if len(done) + len(on_disk) >= STAGE_COUNTS[method]:
            log(f"{runner}: already trained, skipping")
            continue
        log(f"{runner}: training")
        update_status(phase="training", runner=runner)
        code = run([sys.executable, "-u", "-m", f"Stage_5_HiPO_1Pass.{runner}"], WORK / f"train_{runner}.log")
        log(f"{runner}: exit {code}")
        history = CHECKPOINTS / method / "history.json"
        if history.exists():
            shutil.copy(history, WORK / f"history_{method}.json")
        if code != 0:
            update_status(error=f"{runner} exited {code}")

    log("training done; waiting for uploads")
    update_status(phase="uploading")
    stop.set()
    upload_thread.join()

    models = [args.base_model] + [repo for _, repo in sorted(uploaded().items())]
    log(f"evaluating {len(models)} models")
    update_status(phase="evaluating", models=len(models))
    code = run([sys.executable, "-u", "-m", "Experimental.eval_models", "--models", *models,
                "--out", str(WORK / "final_results"), "--limit", str(args.eval_limit),
                "--batch-size", str(args.eval_batch_size), "--no-judge", "--delete-cache"],
               WORK / "eval.log")
    log(f"evaluation exit {code}")
    update_status(phase="done", eval_exit=code)
    (WORK / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
