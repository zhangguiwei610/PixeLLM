#!/usr/bin/env bash
# Launcher for PixeLLM-JiT-H training: the steps of train/jit_h/README.md in one script.
#
#   IMAGENET=/data/ILSVRC2012 JIT_H_OFFICIAL=jit-h-16/checkpoint-last.pth bash train/jit_h/run.sh all
#   bash train/jit_h/run.sh prepare                    # data + initial checkpoint (official JiT-H/16 + codebooks)
#   bash train/jit_h/run.sh train [-- <extra train.py args>]   # resumes from $OUT/train/checkpoint-last.pth
#   bash train/jit_h/run.sh export                     # checkpoint -> config.json + model.safetensors in $OUT/export
#
# Settings (environment variables) [default]:
#   IMAGENET        ILSVRC2012 folder layout <IMAGENET>/{train,val}/<wnid>/*.JPEG   (or HF_PARQUET: directory of the
#   HF_PARQUET      Hugging Face imagenet-1k parquet files); needed by `prepare` unless the data step is done
#   DATA            [/data] root of imagenet256/ (shared with train/ar/run.sh)
#   JIT_H_OFFICIAL  official JiT-H/16 256x256 checkpoint-last.pth (see README, step 2); needed by `prepare`
#   OUT             [runs/jit_h] init.pth, train/ (checkpoints, log.jsonl), export/
#   CODEBOOKS       codebook file of train/codebook/export.py [the codebooks of weights/PixeLLM-JiT-H]
#   NPROC_PER_NODE  [8]   NNODES [1]   NODE_RANK [0]   MASTER_ADDR [127.0.0.1]   MASTER_PORT [29501]
#   BATCH_SIZE      [128] per GPU; the recipe uses a total batch of 1024 (the learning rate follows the total batch)
#   EPOCHS          [40]
#   CKPT            export: checkpoint [$OUT/train/checkpoint-ep$EPOCHS.pth, else checkpoint-last.pth]
#   EMA             export: 0 = live weights, 1 / 2 = EMA 0.9999 / 0.9996 [2]
#   PYTHON [python]  TORCHRUN [torchrun]
#   DRY_RUN=1       print the commands without running them
# Finished preparation steps leave markers in $DATA/.pixellm_done/ (data) and $OUT/init.pth; reruns skip them.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=${DATA:-/data}
OUT=${OUT:-runs/jit_h}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29501}
BATCH_SIZE=${BATCH_SIZE:-128}
EPOCHS=${EPOCHS:-40}
EMA=${EMA:-2}
PYTHON=${PYTHON:-python}
TORCHRUN=${TORCHRUN:-torchrun}
DRY_RUN=${DRY_RUN:-0}
OFFICIAL_SHA256=f89a34c373fce0d5189fad4c8802119028837be94634e535794308ccbcfe2039
MARKS=$DATA/.pixellm_done

run() {
  echo "+ $*"
  [[ $DRY_RUN == 1 ]] || "$@"
}

prepare() {
  if [[ -f $MARKS/imagenet256 ]]; then
    echo "[skip] imagenet256 (done $(cat "$MARKS/imagenet256"); delete $MARKS/imagenet256 to redo)"
  else
    local src
    if [[ -n ${HF_PARQUET:-} ]]; then
      src=(--hf_parquet "$HF_PARQUET")
    elif [[ -n ${IMAGENET:-} ]]; then
      src=(--imagenet "$IMAGENET")
    else
      echo "set IMAGENET (ILSVRC2012 folder layout) or HF_PARQUET (imagenet-1k parquet files)" >&2
      exit 1
    fi
    echo "[step] imagenet256"
    run "$PYTHON" train/data/prepare_imagenet.py "${src[@]}" --out "$DATA/imagenet256"
    if [[ $DRY_RUN != 1 ]]; then
      mkdir -p "$MARKS"
      date -u +%FT%TZ > "$MARKS/imagenet256"
    fi
  fi
  if [[ -f $OUT/init.pth ]]; then
    echo "[skip] initial checkpoint ($OUT/init.pth exists)"
    return 0
  fi
  [[ -n ${JIT_H_OFFICIAL:-} ]] || { echo "set JIT_H_OFFICIAL to the official JiT-H/16 checkpoint-last.pth" >&2; exit 1; }
  if [[ $DRY_RUN != 1 ]]; then
    echo "[check] sha256 of $JIT_H_OFFICIAL"
    [[ $(sha256sum "$JIT_H_OFFICIAL" | cut -d' ' -f1) == "$OFFICIAL_SHA256" ]] || {
      echo "unexpected official checkpoint (sha256 should be $OFFICIAL_SHA256)" >&2; exit 1; }
  fi
  echo "[step] initial checkpoint"
  run mkdir -p "$OUT"
  run "$PYTHON" train/jit_h/init_from_official.py --official "$JIT_H_OFFICIAL" \
    --codebooks "${CODEBOOKS:-weights/PixeLLM-JiT-H/model.safetensors}" --out "$OUT/init.pth"
}

train() {
  local total=$((NPROC_PER_NODE * NNODES * BATCH_SIZE))
  echo "[train] node $NODE_RANK of $NNODES, $NPROC_PER_NODE GPUs per node x batch $BATCH_SIZE = total batch $total"
  [[ $total == 1024 ]] || echo "[note] the recipe uses a total batch of 1024; the learning rate scales with the total batch"
  local launch
  if [[ $NNODES == 1 ]]; then
    launch=("$TORCHRUN" --standalone --nproc_per_node "$NPROC_PER_NODE")
  else
    launch=("$TORCHRUN" --nnodes "$NNODES" --node_rank "$NODE_RANK" --nproc_per_node "$NPROC_PER_NODE"
            --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
  fi
  run "${launch[@]}" train/jit_h/train.py --data_path "$DATA/imagenet256" --init "$OUT/init.pth" \
    --output_dir "$OUT/train" --batch_size "$BATCH_SIZE" --epochs "$EPOCHS" "$@"
}

export_weights() {
  local ckpt=${CKPT:-}
  if [[ -z $ckpt ]]; then
    ckpt=$OUT/train/checkpoint-ep$EPOCHS.pth
    [[ -f $ckpt ]] || ckpt=$OUT/train/checkpoint-last.pth
  fi
  echo "[export] $ckpt (ema $EMA) -> $OUT/export"
  run "$PYTHON" train/jit_h/export.py --ckpt "$ckpt" --ema "$EMA" --out "$OUT/export"
  echo "use it with scripts/demo.py --decoder $OUT/export or scripts/decode_fid.py --decoder $OUT/export"
}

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
  *) sed -n '2,24p' "$0"; exit 1 ;;
esac
