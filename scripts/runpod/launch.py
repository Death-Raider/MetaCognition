"""Start, watch and terminate the RunPod GPU pod from this computer (RunPod REST API v2).

python scripts/runpod/launch.py gpus                      # GPU type ids, prices, availability
python scripts/runpod/launch.py volume --size 300 --dc EUR-IS-4   # network volume (billed until deleted)
python scripts/runpod/launch.py create --gpu "<id>" --budget 70   # pod in the volume's data centre
python scripts/runpod/launch.py setup --phase train       # install code on the pod, start the pipeline
python scripts/runpod/launch.py watch                     # copy results every 15 min; terminate when done
then evaluate on a cheap GPU, reading the models from the Hub:
python scripts/runpod/launch.py create --gpu "NVIDIA A40" --rate 0.59 --budget 20 --no-volume --disk 80
python scripts/runpod/launch.py setup --phase eval && python scripts/runpod/launch.py watch
python scripts/runpod/launch.py status | terminate
--name NAME (before the command) handles a second pod alongside: pod-NAME.json, results in final_results/runpod/NAME/

Reads RUNPOD_API_KEY and HF_TOKEN from the environment (on Windows also from the user's saved variables).
The pod is created with stopAt = the time the budget runs out, so it stops even if this computer is off.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

API = "https://api.runpod.io/v2"
HERE = Path(__file__).resolve().parent
STATE = HERE / "pod.json"  # pod id, start time, cost per hour (git-ignored); see use_name
NAME = ""
VOLUME = HERE / "pod-volume.json"  # network volume id and data centre (git-ignored)
KEY = Path.home() / ".ssh" / "runpod_hipo"
KNOWN_HOSTS = Path.home() / ".ssh" / "runpod_known_hosts"
LOCAL_RESULTS = HERE.parents[1] / "final_results" / "runpod"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
HF_PREFIX = "Death-Raider/HiPO-v2-Olmo3-7B"
# public repos (a free account has only 100 GB private); local copies stay on the network volume too
PIPELINE_ARGS = "--public --keep-local"  # + --phase from `setup`


def use_name(name):
    """Work on the pod called `name` (state pod-<name>.json, results in final_results/runpod/<name>/)."""
    global STATE, NAME
    NAME = name or ""
    STATE = HERE / (f"pod-{name}.json" if name else "pod.json")


def sync_dir():
    return LOCAL_RESULTS / NAME if NAME else LOCAL_RESULTS


def env(name):
    value = os.environ.get(name)
    if not value and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value = winreg.QueryValueEx(key, name)[0]
        except OSError:
            value = None
    if not value:
        sys.exit(f"{name} is not set")
    return value


def api(method, path, **kwargs):
    for attempt in range(5):
        response = httpx.request(method, API + path, headers={"Authorization": f"Bearer {env('RUNPOD_API_KEY')}"},
                                 timeout=60, **kwargs)
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", 10)))
            continue
        if response.status_code >= 400:
            sys.exit(f"{method} {path} -> {response.status_code}: {response.text[:500]}")
        return response.json() if response.content else None
    sys.exit("rate limited")


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(HERE / "watch.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else sys.exit("no pod.json: create a pod first")


def ssh_target(pod):
    direct = (pod.get("ssh") or {}).get("direct")
    if direct:
        return direct["host"], str(direct["port"])
    for port in (pod.get("runtime") or {}).get("ports") or []:
        if port.get("private") == 22 and port.get("public"):
            return port["ip"], str(port["public"])
    return None


def ssh_args(host, port):
    # -n and no stdin: a detached watcher's ssh otherwise hung for hours waiting on an inherited input handle
    return ["-n", "-i", str(KEY), "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
            "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"]


SSH_TIMEOUT = 300  # seconds for any one command or copy


def ssh(pod, command, check=True):
    host, port = ssh_target(pod) or sys.exit("pod has no SSH address yet")
    result = subprocess.run(["ssh", *ssh_args(host, port), "-p", port, f"root@{host}", command],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            stdin=subprocess.DEVNULL, timeout=SSH_TIMEOUT)
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-500:])
    return result.stdout


def sync(pod):
    """Copy the pod's pipeline folder (status, logs, histories, evaluation answers) to this computer."""
    host, port = ssh_target(pod)
    local = sync_dir()
    local.mkdir(parents=True, exist_ok=True)
    tar = local / "pipeline.tar"
    with open(tar, "wb") as out:
        result = subprocess.run(["ssh", *ssh_args(host, port), "-p", port, f"root@{host}",
                                 "tar -C /workspace -cf - pipeline"], stdout=out, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, timeout=SSH_TIMEOUT)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace")[-300:])
    subprocess.run(["tar", "-xf", str(tar), "-C", str(local)], check=True)
    tar.unlink()


def cmd_gpus(_):
    data = api("GET", "/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD"})
    for gpu in sorted(data["gpus"], key=lambda g: g["price"].get("secure") or 99):
        if gpu["price"].get("secure"):
            centres = ",".join(f"{d['id']}({d['availability']})" for d in gpu.get("dataCenters") or [])
            print(f"{gpu['id']:44} {gpu['memory']:>4} GB  ${gpu['price']['secure']:<5} {centres}")


def cmd_volume(args):
    if VOLUME.exists():
        sys.exit(f"{VOLUME} exists: {VOLUME.read_text()}")
    volume = api("POST", "/network-volumes", json={"name": "hipo-workspace", "size": args.size, "dataCenter": args.dc})
    VOLUME.write_text(json.dumps({"id": volume["id"], "dataCenter": volume["dataCenter"], "size": volume["size"]}, indent=2))
    log(f"created network volume {volume['id']}: {volume['size']} GB in {volume['dataCenter']}")


def cmd_create(args):
    if STATE.exists():
        sys.exit(f"{STATE} exists: a pod may still be running. Terminate it or delete the file first.")
    if not KEY.exists():
        KEY.parent.mkdir(exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "runpod-hipo", "-f", str(KEY)], check=True,
                       capture_output=True)
    hours = (args.budget - args.reserve) / args.rate
    stop_at = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)
    body = {
        "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%SZ"),  # the pod stops itself when the budget runs out
        "name": "hipo-olmo3-7b" + (f"-{NAME}" if NAME else ""), "image": IMAGE, "cloud": "SECURE", "disk": args.disk, "ports": ["22/tcp"],
        "gpu": {"id": args.gpu, "count": 1},
        # the network volume replaces the pod's own /workspace and outlives the pod; an eval pod
        # (--no-volume) reads the models from the Hub instead, so it can run where the volume's GPU is not
        **({"dataCenterIds": [json.loads(VOLUME.read_text())["dataCenter"]],
            "mounts": {"network": [{"volumeId": json.loads(VOLUME.read_text())["id"], "path": "/workspace"}]}}
           if VOLUME.exists() and not args.no_volume else {}),
        **({"dataCenterIds": [args.dc]} if args.dc and (args.no_volume or not VOLUME.exists()) else {}),
        "env": {"PUBLIC_KEY": KEY.with_suffix(".pub").read_text().strip(), "HF_TOKEN": env("HF_TOKEN"),
                "HF_PREFIX": HF_PREFIX},
    }
    pod = api("POST", "/pods", json=body)
    cost = float(pod.get("cost") or 0)
    if not cost or cost > args.rate * 1.02:  # the stop time assumed --rate
        api("DELETE", f"/pods/{pod['id']}")
        sys.exit(f"pod costs ${cost}/h, not about ${args.rate}/h: terminated it again")
    STATE.write_text(json.dumps({"id": pod["id"], "created": time.time(), "cost_per_hour": cost,
                                 "stop_at": stop_at.isoformat(), "budget": args.budget}, indent=2))
    log(f"created pod {pod['id']} at ${cost}/h; stops itself at {stop_at:%Y-%m-%d %H:%M} UTC ({hours:.1f} h)")


def wait_running(pod_id, timeout=1800):
    start = time.time()
    while time.time() - start < timeout:
        pod = api("GET", f"/pods/{pod_id}")
        if pod["status"] == "RUNNING" and ssh_target(pod):
            return pod
        if pod["status"] in ("ERROR", "TERMINATED", "EXITED"):
            sys.exit(f"pod is {pod['status']}")
        time.sleep(15)
    sys.exit("pod did not start in 30 minutes")


def cmd_setup(args):
    s = state()
    pod = wait_running(s["id"])
    for attempt in range(10):  # sshd may need a moment after RUNNING
        try:
            ssh(pod, "echo ok")
            break
        except RuntimeError:
            time.sleep(15)
    # run the script from a fresh pull: raw.githubusercontent.com can serve a copy minutes old
    repo = "/workspace/MetaCognition"
    fetch = (f"if [ -d {repo} ]; then git -C {repo} pull -q; "
             f"else git clone -q https://github.com/Death-Raider/MetaCognition.git {repo}; fi")
    pipeline_args = PIPELINE_ARGS.replace(" --keep-local", "") if args.no_keep_local else PIPELINE_ARGS
    if args.runners:
        pipeline_args += f" --runners {args.runners}"
    if getattr(args, "only", None):
        pipeline_args += f" --only {args.only}"
    if getattr(args, "eval_prompt", None):
        pipeline_args += f" --eval-prompt {args.eval_prompt}"
    print(ssh(pod, f"{fetch} && HF_PREFIX={HF_PREFIX} bash {repo}/scripts/runpod/pod_setup.sh "
                   f"{pipeline_args} --phase {args.phase}"))
    log(f"pipeline started{' on ' + NAME if NAME else ''} (phase {args.phase}{', ' + args.runners if args.runners else ''})")


def cmd_status(_):
    s = state()
    pod = api("GET", f"/pods/{s['id']}")
    spent = (time.time() - s["created"]) / 3600 * s["cost_per_hour"]
    print(f"pod {pod['status']}, ${s['cost_per_hour']}/h, about ${spent:.2f} so far of ${s['budget']}")
    if pod["status"] == "RUNNING" and ssh_target(pod):
        print(ssh(pod, "cat /workspace/pipeline/status.json; tail -5 /workspace/pipeline/pipeline.log", check=False))


def cmd_terminate(_):
    s = state()
    api("DELETE", f"/pods/{s['id']}")
    STATE.rename(STATE.with_name(f"pod-{s['id']}-terminated.json"))
    log(f"terminated pod {s['id']}")


def cmd_watch(args):
    """Every 15 min: copy results here. When the pipeline is DONE or the pod has stopped: final copy, terminate."""
    s = state()
    while True:
        try:
            pod = api("GET", f"/pods/{s['id']}")
        except (Exception, SystemExit) as error:  # API or network down for a moment: the pod stops at stopAt anyway
            log(f"status check failed: {error}")
            time.sleep(60)
            continue
        spent = (time.time() - s["created"]) / 3600 * s["cost_per_hour"]
        if pod["status"] != "RUNNING":
            log(f"{NAME + ': ' if NAME else ''}pod is {pod['status']} (about ${spent:.2f}); terminating")
            cmd_terminate(args)
            return
        try:
            done = ssh(pod, "test -f /workspace/pipeline/DONE && echo yes || echo no").strip() == "yes"
            sync(pod)
            status = json.loads((sync_dir() / "pipeline" / "status.json").read_text())
            log(f"{NAME + ': ' if NAME else ''}about ${spent:.2f}; phase {status.get('phase')}, runner {status.get('runner')}, "
                f"uploaded {status.get('uploaded', 0)}")
        except Exception as error:  # network blip: try again next round
            log(f"check failed: {error}")
            done = False
        if done:
            log(f"{NAME + ': ' if NAME else ''}pipeline DONE; results copied; terminating")
            cmd_terminate(args)
            return
        time.sleep(args.every * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="", help="a second pod alongside the main one (not 'volume')")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("gpus")
    create = sub.add_parser("create")
    create.add_argument("--gpu", required=True, help="GPU type id from `gpus`")
    create.add_argument("--budget", type=float, default=70, help="total dollars; sets the pod's stop time")
    create.add_argument("--reserve", type=float, default=2, help="dollars kept back for disk and rounding")
    create.add_argument("--rate", type=float, default=5.29, help="expected $/h; a pod costing more is terminated")
    create.add_argument("--disk", type=int, default=50, help="container disk, GB (data goes on the network volume)")
    create.add_argument("--no-volume", action="store_true", help="eval pod: no network volume, models come from the Hub")
    create.add_argument("--dc", help="data centre for a pod without the volume (any, if left out)")
    volume = sub.add_parser("volume")
    volume.add_argument("--size", type=int, default=300, help="GB; can grow later, never shrink")
    volume.add_argument("--dc", default="EUR-IS-4", help="data centre; must offer the GPU")
    setup = sub.add_parser("setup")
    setup.add_argument("--phase", choices=["all", "train", "eval"], default="all")
    setup.add_argument("--runners", help="train only these, e.g. individual (default: all)")
    setup.add_argument("--eval-prompt", help="eval phase: 'zero-shot' or a prompt file relative to the repo")
    setup.add_argument("--only", help="eval phase: just these models, e.g. individual-1-Rq-only,sequential-4-balanced")
    setup.add_argument("--no-keep-local", action="store_true", help="delete each checkpoint once uploaded (no volume)")
    sub.add_parser("status")
    sub.add_parser("terminate")
    watch = sub.add_parser("watch")
    watch.add_argument("--every", type=int, default=15, help="minutes between checks")
    args = parser.parse_args()
    if args.name == "volume":
        parser.error("--name volume would clash with pod-volume.json")
    use_name(args.name)
    globals()[f"cmd_{args.command}"](args)
