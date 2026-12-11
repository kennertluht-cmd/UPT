#!/bin/bash
# Main run on a rented GPU: generates answers for the given models one after another.
# Grading is done later on the Mac (no GPU needed, OpenAI key stays off the pod).
# Usage (inside /workspace/UPT):
#   nohup bash run_all.sh 1.5B 7B 14B > run.log 2>&1 &
#   tail -f run.log        # watch progress, Ctrl+C only stops watching

cd "$(dirname "$0")"
export HF_HOME=/workspace/hf_cache     # models go to the volume disk, not the small container disk
mkdir -p results/vllm
nvidia-smi > results/vllm/gpu_$(date +%Y%m%d_%H%M).txt
pip freeze > results/vllm/environment.txt

for m in "$@"; do
    echo "=== $m started $(date) ==="
    python run_eval.py --backend vllm --model "$m" --condition all --skip_grading
    echo "=== $m finished with exit code $? at $(date) ==="
done
echo "=== ALL DONE $(date) ==="