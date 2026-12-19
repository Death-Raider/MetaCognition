#!/usr/bin/env bash
# Run on the pod over SSH: installs the code and starts the pipeline in the background.
#   HF_PREFIX=Death-Raider/HiPO-v2-Qwen2.5-7B bash pod_setup.sh [--public]
# Needs HF_TOKEN in the pod's environment (set when the pod is created).
set -euo pipefail
export HF_HOME=/workspace/hf PIPELINE_DIR=/workspace/pipeline
mkdir -p "$PIPELINE_DIR"
cd /workspace
if [ -d MetaCognition ]; then git -C MetaCognition pull -q; else git clone -q https://github.com/Death-Raider/MetaCognition.git; fi
cd MetaCognition
# torch comes with the image; ray, peft and trl are only for optional scripts
pip install -q "transformers>=4.56" datasets huggingface_hub hf_transfer tqdm httpx pandas sympy protobuf sentencepiece accelerate
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
nohup python -u scripts/runpod/pod_pipeline.py --hf-prefix "$HF_PREFIX" "$@" > "$PIPELINE_DIR/console.log" 2>&1 &
echo "pipeline started, pid $!"
