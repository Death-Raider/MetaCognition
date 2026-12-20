"""Wait until the training pod finishes another epoch, then print the new history records and exit.

python scripts/runpod/next_epoch.py [--state pod.json] [--seen N]
Polls the pod's checkpoints/*/history.json over SSH every 3 minutes (read-only).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch  # noqa: E402

READ = ("for m in sft sequential individual; do f=/workspace/MetaCognition/checkpoints/$m/history.json; "
        "[ -f $f ] && echo \"@@$m\" && cat $f && echo; done; echo @@end")


def records(pod):
    out, method, text = {}, None, []
    for line in launch.ssh(pod, READ, check=False).splitlines():
        if line.startswith("@@"):
            if method and text:
                out[method] = json.loads("\n".join(text))
            method, text = line[2:], []
        else:
            text.append(line)
    return [(m, r) for m in ("sft", "sequential", "individual") for r in out.get(m, [])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default="pod.json")
    parser.add_argument("--seen", type=int, help="records already seen (default: as many as there are now)")
    args = parser.parse_args()
    launch.STATE = launch.HERE / args.state
    pod_id = launch.state()["id"]
    seen = args.seen
    while True:
        try:
            pod = launch.api("GET", f"/pods/{pod_id}")
            if pod["status"] != "RUNNING":
                print(f"pod {pod_id} is {pod['status']}")
                return
            recs = records(pod)
        except (Exception, SystemExit) as error:
            print("check failed:", error, flush=True)
            time.sleep(180)
            continue
        if seen is None:
            seen = len(recs)
        if len(recs) > seen:
            for method, r in recs[seen:]:
                print(json.dumps({"method": method, "name": r["name"], "epoch": r["epoch"], "lr": r["lr"],
                                  "loss": round(r["loss"], 5), "holdout": round(r.get("holdout_loss", -1), 5),
                                  "held_components": {k: round(v, 4) for k, v in r.get("holdout_component_losses", {}).items()},
                                  "kept": r.get("kept"), "peak_gib": round(r.get("peak_gpu_gib", 0), 1)}))
            print(f"records now {len(recs)}; at {time.strftime('%H:%M')}")
            return
        time.sleep(180)


if __name__ == "__main__":
    main()
