"""Unattended: watch the training pod to the end, then evaluate on a cheap GPU, then stop.

python scripts/runpod/chain.py        # run detached; logs to scripts/runpod/watch.log

1. watch the training pod (copies results every 15 min, terminates it when training is DONE or it stopped)
2. only if training finished ("trained"): create an eval pod without the volume, trying the GPUs in
   EVAL_GPUS in order, run the eval phase and watch it to the end
The network volume is kept (it holds local copies of the models); delete it when done.
"""
import argparse
import json
import time

import launch

# (GPU id, $/h): 48 GB, as OLMo-3's KV cache needs at batch 32
EVAL_GPUS = [("NVIDIA A40", 0.59), ("NVIDIA RTX A6000", 0.69), ("NVIDIA L40S", 1.09)]
EVAL_BUDGET = 20


def main():
    launch.log("chain: watching the training pod")
    launch.cmd_watch(argparse.Namespace(every=15))
    status_file = launch.LOCAL_RESULTS / "pipeline" / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    if status.get("phase") != "trained":
        launch.log(f"chain: training did not finish (phase {status.get('phase')}); no eval pod")
        return
    if status.get("not_uploaded"):
        launch.log(f"chain: not on the Hub, so not evaluated: {status['not_uploaded']}")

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
    launch.cmd_setup(argparse.Namespace(phase="eval"))
    launch.cmd_watch(argparse.Namespace(every=15))
    launch.log("chain: all done")


if __name__ == "__main__":
    main()
