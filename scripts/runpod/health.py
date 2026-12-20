"""One health report for every live training pod; flags anything that needs action.

python scripts/runpod/health.py [--wait MIN]     (--wait: sleep first, for a background check)
Read-only: pod status, latest training line and its age, errors, GPU use, pipeline phase, spend.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch  # noqa: E402

BALANCE = 103.53  # what the user had on 2026-12-19
STALL_MIN = 10

PROBE = ("cd /workspace/pipeline 2>/dev/null || exit 0; f=$(ls -t train_*.log 2>/dev/null | head -1); "
         "echo \"LOG $f $(( $(date +%s) - $(stat -c %Y $f 2>/dev/null || echo 0) ))\"; "
         "echo \"LINE $(tail -c 1500 $f | tr '\\r' '\\n' | grep -v '^$' | tail -1 | cut -c1-110)\"; "
         "echo \"OOM $(cat train_*.log 2>/dev/null | grep -c 'out of memory')\"; "
         "echo \"TRACE $(cat train_*.log 2>/dev/null | grep -c Traceback)\"; "
         "echo \"PHASE $(python3 -c 'import json;s=json.load(open(\"status.json\"));print(s.get(\"phase\"),s.get(\"runner\"),s.get(\"uploaded\",0))' 2>/dev/null)\"; "
         "echo \"DONE $(test -f DONE && echo yes || echo no)\"; "
         "echo \"GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)\"")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=float, default=0, help="minutes to sleep before checking")
    args = parser.parse_args()
    time.sleep(args.wait * 60)

    spent, flags = 0.0, []
    # every pod ever created this run, live or terminated, for the spend total
    for path in sorted(launch.HERE.glob("pod*.json")):
        if path.name == "pod-volume.json":
            continue
        s = json.loads(path.read_text())
        if "terminated" in path.name:
            continue  # its spend is in watch.log; live pods only below
        name = path.stem[4:] if path.stem.startswith("pod-") else ""
        launch.use_name(name)
        try:
            pod = launch.api("GET", f"/pods/{s['id']}")
        except (Exception, SystemExit) as error:
            flags.append(f"{name or 'main'}: API error {error}")
            continue
        hours = (time.time() - s["created"]) / 3600
        spent += hours * s["cost_per_hour"]
        print(f"== {name or 'main'} {s['id']} {pod['status']} | {hours:.1f} h, ${hours * s['cost_per_hour']:.2f}")
        if pod["status"] != "RUNNING":
            flags.append(f"{name or 'main'}: pod is {pod['status']}")
            continue
        try:
            out = launch.ssh(pod, PROBE, check=False)
        except Exception as error:
            flags.append(f"{name or 'main'}: ssh failed {error}")
            continue
        info = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
        print("   ", out.encode("ascii", "replace").decode().replace("\n", "\n    ").rstrip())
        age = int(info.get("LOG", "x 0").split()[-1] or 0)
        if age > STALL_MIN * 60:
            flags.append(f"{name or 'main'}: training log silent for {age // 60} min")
        gpu = info.get("GPU", "0, 0").split(",")[0].strip()
        if gpu.isdigit() and int(gpu) < 50 and info.get("DONE") != "yes":
            flags.append(f"{name or 'main'}: GPU at {gpu}%")
        if info.get("DONE") == "yes":
            flags.append(f"{name or 'main'}: DONE (the watcher should terminate it within 15 min)")
    print(f"spend: live pods ${spent:.2f} (plus earlier terminated pods and the volume); balance was ${BALANCE}")
    print("FLAGS:", "; ".join(flags) if flags else "none")


if __name__ == "__main__":
    main()
