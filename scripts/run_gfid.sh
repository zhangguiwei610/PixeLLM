#!/usr/bin/env bash
# gFID-50K of PixeLLM on one node with 8 GPUs (the setting of the reported number).
#   bash scripts/run_gfid.sh [run_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:-runs/gfid}
NPROC=${NPROC:-8}
mkdir -p "$RUN"
torchrun --standalone --nproc_per_node "$NPROC" scripts/sample_codes.py --ar weights/PixeLLM-AR --out "$RUN" \
  --per_class 200 --min_p 0.02 --temperature 1.0 --seed 1 --batch 250
python scripts/select_codes.py --samples "$RUN/samples.npy" --out "$RUN/selected.npy" --per_class 50 --thr 0.5
torchrun --standalone --nproc_per_node "$NPROC" scripts/decode_fid.py --decoder weights/PixeLLM-JiT-H \
  --codes "$RUN/selected.npy" --out "$RUN/decode" --cfg 3.0 --steps 50 --noise_seed 1 --batch 250
cat "$RUN/decode/summary.json"
