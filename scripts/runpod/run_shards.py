"""Evaluate models under several prompts on parallel eval pods, one pod per shard (one prompt, a few models).

Each shard: create a small-GPU pod (A40, else RTX A6000, else L40S), start the eval phase with its prompt and models,
then watch it; the watcher copies the results to final_results/runpod/<shard>/pipeline/ and terminates the pod
when it is DONE. Run it detached; it returns when every watcher has.

    python -u scripts/runpod/run_shards.py            # all shards
    python -u scripts/runpod/run_shards.py zs-a cot   # just these
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCH = [sys.executable, "-u", str(HERE / "launch.py")]
INSTR = "Stage_5_HiPO_1Pass/instructions/"
ALLEN_SFT, ALLEN_DPO = "allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO"
HALF_A = [ALLEN_SFT, ALLEN_DPO, "sft-0-SFT", "individual-0-DPO", "individual-1-Rq-only", "individual-2-Mt-only"]
HALF_B = ["individual-3-Ra-only", *[f"sequential-{i}-{n}" for i, n in
                                    enumerate(["Rq-bias", "Mt-bias", "Ra-bias", "full-bias", "balanced"])]]
KEY4 = [ALLEN_SFT, "sft-0-SFT", "individual-0-DPO", "sequential-3-full-bias"]
SHARDS = {  # name: (prompt, models)
    "zs-a": ("zero-shot", HALF_A), "zs-b": ("zero-shot", HALF_B),
    "rq-a": (INSTR + "instruction.txt", HALF_A), "rq-b": (INSTR + "instruction.txt", HALF_B),
    "cot": (INSTR + "instruction_cot.txt", KEY4), "refl": (INSTR + "instruction_reflection.txt", KEY4),
    "selfc": (INSTR + "instruction_self_consistant.txt", KEY4), "socr": (INSTR + "instruction_socratic.txt", KEY4),
}
GPUS = [("NVIDIA A40", 0.59), ("NVIDIA RTX A6000", 0.69), ("NVIDIA L40S", 1.09)]
BUDGET = 4.5  # dollars per pod: about 6.8 h on an A40 before the pod stops itself


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(HERE / "shards.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def launch(name, *args):
    r = subprocess.run([*LAUNCH, "--name", name, *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def start(name, prompt, models):
    for gpu, rate in GPUS:
        code, out = launch(name, "create", "--gpu", gpu, "--rate", str(rate), "--budget", str(BUDGET),
                           "--reserve", "0.5", "--no-volume", "--disk", "80")
        if code == 0:
            log(f"{name}: {out.splitlines()[-1] if out else 'created'} ({gpu})")
            break
        log(f"{name}: no {gpu}: {out.splitlines()[-1] if out else code}")
    else:
        log(f"{name}: NO GPU AVAILABLE, skipped")
        return None
    code, out = launch(name, "setup", "--phase", "eval", "--only", ",".join(models), "--eval-prompt", prompt)
    if code != 0:
        log(f"{name}: SETUP FAILED: {out[-500:]}; terminating")
        launch(name, "terminate")
        return None
    log(f"{name}: eval started ({prompt}, {len(models)} models)")
    watch_log = open(HERE / f"watch-{name}.log", "a", encoding="utf-8")
    return subprocess.Popen([*LAUNCH, "--name", name, "watch"], stdout=watch_log, stderr=subprocess.STDOUT)


def main():
    names = sys.argv[1:] or list(SHARDS)
    watchers = {}
    for name in names:
        prompt, models = SHARDS[name]
        proc = start(name, prompt, models)
        if proc:
            watchers[name] = proc
    log(f"watching {len(watchers)} pods: {', '.join(watchers)}")
    for name, proc in watchers.items():
        proc.wait()
        log(f"{name}: watcher finished (exit {proc.returncode})")
    log("all shards finished")


if __name__ == "__main__":
    main()
