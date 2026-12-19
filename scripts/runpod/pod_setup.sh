#!/usr/bin/env bash
# Run on the pod over SSH: installs the code and starts the pipeline in the background.
#   HF_PREFIX=Death-Raider/HiPO-v2-Olmo3-7B bash pod_setup.sh [--public]
# Needs HF_TOKEN in the pod's environment (set when the pod is created).
# Everything lives in /workspace (the network volume), so a new pod resumes where the last one stopped.
set -euo pipefail
# variables set at pod creation (HF_TOKEN, HF_PREFIX) reach the container's own process, not SSH sessions;
# RunPod also writes them here
if [ -f /etc/rp_environment ]; then set -a; . /etc/rp_environment; set +a; fi
: "${HF_TOKEN:?HF_TOKEN is not set on the pod}"
export HF_HOME=/workspace/hf PIPELINE_DIR=/workspace/pipeline
mkdir -p "$PIPELINE_DIR"
cd /workspace
if [ -d MetaCognition ]; then git -C MetaCognition pull -q; else git clone -q https://github.com/Death-Raider/MetaCognition.git; fi
cd MetaCognition
# The image's Python is "externally managed" (PEP 668), so packages go in a venv on the volume that
# still sees the image's own torch (--system-site-packages). ray, peft and trl are only for optional scripts.
if [ ! -x /workspace/venv/bin/python ]; then python3 -m venv --system-site-packages /workspace/venv; fi
PY=/workspace/venv/bin/python
$PY -m pip install -q "transformers>=4.57.1" datasets huggingface_hub hf_transfer tqdm httpx pandas sympy protobuf sentencepiece accelerate
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
rm -f "$PIPELINE_DIR/DONE"  # from an earlier phase on this volume
nohup $PY -u scripts/runpod/pod_pipeline.py --hf-prefix "$HF_PREFIX" "$@" > "$PIPELINE_DIR/console.log" 2>&1 &
echo "pipeline started, pid $!"
