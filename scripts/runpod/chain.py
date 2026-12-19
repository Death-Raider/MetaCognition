"""Unattended: watch the training pods to the end, then evaluate on a cheap GPU, then stop.

python scripts/runpod/chain.py [--pods ,ablation]   # run detached; logs to scripts/runpod/watch.log

1. watch every training pod at once ("" = the main pod, pod.json; "ablation" = pod-ablation.json): each
   watcher copies results every 15 min and terminates its pod when it is DONE or has stopped
2. only if every pod finished training ("trained"): create an eval pod without the volume, trying the GPUs
   in EVAL_GPUS in order, run the eval phase (every uploaded model, read from the Hub) and watch it
The network volume is kept (it holds local copies of the models); delete it when done.
"""
import argparse
import json
import subprocess
import sys
import time

import launch

# (GPU id, $/h): 48 GB, as OLMo-3's KV cache needs at batch 32
EVAL_GPUS = [("NVIDIA A40", 0.59), ("NVIDIA RTX A6000", 0.69), ("NVIDIA L40S", 1.09)]
EVAL_BUDGET = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pods", default="", help="comma-separated pod names; '' is the main pod")
    names = parser.parse_args().pods.split(",")

    launch.log(f"chain: watching {', '.join(n or 'main' for n in names)}")
    watchers = [subprocess.Popen([sys.executable, "-u", str(launch.HERE / "launch.py"), "--name", name, "watch"])
                for name in names]
    for watcher in watchers:
        watcher.wait()

    phases = {}
    for name in names:
        status_file = (launch.LOCAL_RESULTS / name if name else launch.LOCAL_RESULTS) / "pipeline" / "status.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        phases[name or "main"] = status.get("phase")
        if status.get("not_uploaded"):
            launch.log(f"chain: {name or 'main'}: not on the Hub, so not evaluated: {status['not_uploaded']}")
    if any(phase != "trained" for phase in phases.values()):
        launch.log(f"chain: not every pod finished training {phases}; no eval pod")
        return

    launch.use_name("eval")
    for gpu, rate in EVAL_GPUS:
        try:
            launch.cmd_create(argparse.Namespace(gpu=gpu, budget=EVAL_BUDGET, reserve=0.5, rate=rate, disk=80,
                                                 no_volume=True, dc=None))
            break
        except (Exception, SystemExit) as error:
            launch.log(f"chain: no {gpu}: {error}")
            time.sleep(30)
    else:
        launch.log("chain: no eval GPU available; run the eval phase by hand")
        return
    launch.cmd_setup(argparse.Namespace(phase="eval", runners=None, no_keep_local=True))
    launch.cmd_watch(argparse.Namespace(every=15))
    launch.log("chain: all done")


if __name__ == "__main__":
    main()
