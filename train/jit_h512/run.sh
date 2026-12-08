#!/usr/bin/env bash
# Launcher for the 512x512 decoder (JiT-H/32 with the code context): the steps of train/jit_h512/README.md.
#
#   MODE=imagenet IMAGENET=/path/ILSVRC2012 JIT_H32_OFFICIAL=/path/jit-h-32/checkpoint-last.pth \
#       bash train/jit_h512/run.sh all        # ImageNet, class-conditional, from the official JiT-H/32
#   MODE=t2i CAPTIONS=/path/data/captions.jsonl IMAGE_ROOT=/path/data \
#       bash train/jit_h512/run.sh all        # (image, prompt) data, no class, from INIT
#   bash train/jit_h512/run.sh prepare | train [-- <extra train.py args>] | export
#
# Settings (environment variables) [default]:
#   MODE            imagenet | t2i  (required)
#   DATA            [/data] root of imagenet256/ (MODE=imagenet; shared with the other launchers)
#   IMAGENET / HF_PARQUET   ImageNet source (MODE=imagenet, see train/README.md); needed unless the data step is done
#   JIT_H32_OFFICIAL        official JiT-H/32 512x512 checkpoint-last.pth (MODE=imagenet prepare)
#   CODEBOOKS       codebook file of train/codebook/export.py [the codebooks of weights/PixeLLM-JiT-H] (MODE=imagenet)
#   T2I_DATA        [$DATA/t2i] output of train/data/prepare_t2i.py (MODE=t2i)
#   CAPTIONS, IMAGE_ROOT    JSONL of {"image", "prompt"} pairs and the base of its relative image paths (MODE=t2i);
#                   needed unless the data step is done
#   INIT            MODE=t2i: initial weights, a decoder directory (config.json + model.safetensors) [runs/jit_h512/export]
#   OUT             [runs/jit_h512 for imagenet, runs/t2i/jit_h512 for t2i]: init.pth, train/, export/
#   NPROC_PER_NODE  [8]   NNODES [1]   NODE_RANK [0]   MASTER_ADDR [127.0.0.1]   MASTER_PORT [29503]
#   BATCH_SIZE      [256] per GPU (total 2048 with 8 GPUs; the learning rate 2e-4 is set for 2048)
#   EPOCHS          [imagenet 40, t2i 25]
#   CKPT / EMA      export: checkpoint [$OUT/train/checkpoint-last.pth], EMA [2]
#   PYTHON [python]  TORCHRUN [torchrun]   DRY_RUN=1: print the commands only
set -euo pipefail
cd "$(dirname "$0")/../.."

MODE=${MODE:?set MODE=imagenet or MODE=t2i}
[[ $MODE == imagenet || $MODE == t2i ]] || { echo "MODE must be imagenet or t2i" >&2; exit 1; }
DATA=${DATA:-/data}
T2I_DATA=${T2I_DATA:-$DATA/t2i}
if [[ $MODE == imagenet ]]; then OUT=${OUT:-runs/jit_h512}; EPOCHS=${EPOCHS:-40}; else OUT=${OUT:-runs/t2i/jit_h512}; EPOCHS=${EPOCHS:-25}; fi
INIT=${INIT:-runs/jit_h512/export}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29503}
BATCH_SIZE=${BATCH_SIZE:-256}
EMA=${EMA:-2}
PYTHON=${PYTHON:-python}
TORCHRUN=${TORCHRUN:-torchrun}
DRY_RUN=${DRY_RUN:-0}

run() {
  echo "+ $*"
  [[ $DRY_RUN == 1 ]] || "$@"
}

mark() {  # mark <dir> <name>: record a finished data step
  [[ $DRY_RUN == 1 ]] && return 0
  mkdir -p "$1/.pixellm_done"
  date -u +%FT%TZ > "$1/.pixellm_done/$2"
}

prepare_imagenet() {
  if [[ -f $DATA/.pixellm_done/imagenet512jpg ]]; then
    echo "[skip] ImageNet 256 + 512 data (done; delete $DATA/.pixellm_done/imagenet512jpg to redo)"
  else
    local src
    if [[ -n ${HF_PARQUET:-} ]]; then src=(--hf_parquet "$HF_PARQUET")
    elif [[ -n ${IMAGENET:-} ]]; then src=(--imagenet "$IMAGENET")
    else echo "set IMAGENET (ILSVRC2012 folder layout) or HF_PARQUET (imagenet-1k parquet files)" >&2; exit 1; fi
    echo "[step] ImageNet 256 crops + original images for the 512 crops"
    run "$PYTHON" train/data/prepare_imagenet.py "${src[@]}" --out "$DATA/imagenet256" --splits train --jpeg512
    mark "$DATA" imagenet512jpg
  fi
  if [[ -f $OUT/init.pth ]]; then
    echo "[skip] initial checkpoint ($OUT/init.pth exists)"
    return 0
  fi
  [[ -n ${JIT_H32_OFFICIAL:-} ]] || { echo "set JIT_H32_OFFICIAL to the official JiT-H/32 checkpoint-last.pth" >&2; exit 1; }
  echo "[step] initial checkpoint"
  run mkdir -p "$OUT"
  run "$PYTHON" train/jit_h512/init_from_official.py --official "$JIT_H32_OFFICIAL" \
    --codebooks "${CODEBOOKS:-weights/PixeLLM-JiT-H/model.safetensors}" --out "$OUT/init.pth"
}

prepare_t2i() {
  if [[ -f $T2I_DATA/.pixellm_done/t2i ]]; then
    echo "[skip] text-to-image data (done; delete $T2I_DATA/.pixellm_done/t2i to redo)"
  else
    [[ -n ${CAPTIONS:-} ]] || { echo "set CAPTIONS to the JSONL of {\"image\", \"prompt\"} pairs" >&2; exit 1; }
    echo "[step] text-to-image data"
    run "$PYTHON" train/data/prepare_t2i.py --captions "$CAPTIONS" --image_root "${IMAGE_ROOT:-}" --out "$T2I_DATA"
    mark "$T2I_DATA" t2i
  fi
}

train() {
  local total=$((NPROC_PER_NODE * NNODES * BATCH_SIZE))
  echo "[train] $MODE: node $NODE_RANK of $NNODES, $NPROC_PER_NODE GPUs per node x batch $BATCH_SIZE = total batch $total"
  [[ $total == 2048 ]] || echo "[note] the recipe uses a total batch of 2048 with --lr 2e-4"
  local launch data init
  if [[ $NNODES == 1 ]]; then
    launch=("$TORCHRUN" --standalone --nproc_per_node "$NPROC_PER_NODE")
  else
    launch=("$TORCHRUN" --nnodes "$NNODES" --node_rank "$NODE_RANK" --nproc_per_node "$NPROC_PER_NODE"
            --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
  fi
  if [[ $MODE == imagenet ]]; then data=$DATA/imagenet256; init=$OUT/init.pth; else data=$T2I_DATA; init=$INIT; fi
  run "${launch[@]}" train/jit_h512/train.py --mode "$MODE" --data_path "$data" --init "$init" \
    --output_dir "$OUT/train" --batch_size "$BATCH_SIZE" --epochs "$EPOCHS" "$@"
}

export_weights() {
  local ckpt=${CKPT:-$OUT/train/checkpoint-last.pth}
  echo "[export] $ckpt (ema $EMA) -> $OUT/export"
  run "$PYTHON" train/jit_h512/export.py --ckpt "$ckpt" --ema "$EMA" --out "$OUT/export"
}

prepare() { if [[ $MODE == imagenet ]]; then prepare_imagenet; else prepare_t2i; fi; }

cmd=${1:-}
shift || true
[[ ${1:-} == -- ]] && shift
case $cmd in
  prepare) prepare ;;
  train) train "$@" ;;
  export) export_weights ;;
  all)
    [[ $NNODES == 1 ]] || { echo "'all' runs on one node; for several nodes use prepare, then train on every node" >&2; exit 1; }
    prepare
    train "$@"
    export_weights
    ;;
  *) sed -n '2,27p' "$0"; exit 1 ;;
esac
