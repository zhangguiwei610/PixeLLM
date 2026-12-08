#!/usr/bin/env bash
# Launcher for the codebook training: the steps of train/codebook/README.md in one script.
#
#   IMAGENET=/data/ILSVRC2012 DATA=/data bash train/codebook/run.sh all   # data, training, export, evaluation
#   bash train/codebook/run.sh train [-- <extra train.py args>]          # resumes from $OUT/checkpoint-last.pth
#   bash train/codebook/run.sh export                                    # -> $OUT/codebooks.safetensors
#   bash train/codebook/run.sh eval                                      # usage / error on the validation images
# Then train the two models on these codebooks:
#   CODEBOOKS=$OUT/codebooks.safetensors bash train/ar/run.sh all
#   CODEBOOKS=$OUT/codebooks.safetensors JIT_H_OFFICIAL=... bash train/jit_h/run.sh all
#
# Settings (environment variables) [default]:
#   IMAGENET        ILSVRC2012 folder layout <IMAGENET>/{train,val}/<wnid>/*.JPEG   (or HF_PARQUET: directory of the
#   HF_PARQUET      Hugging Face imagenet-1k parquet files); needed unless the data step is done
#   DATA            [/data] root of imagenet256/ (shared with train/ar/run.sh and train/jit_h/run.sh)
#   OUT             [runs/codebook] checkpoints, log.jsonl, codebooks.safetensors
#   NPROC_PER_NODE  [8]   NNODES [1]   NODE_RANK [0]   MASTER_ADDR [127.0.0.1]   MASTER_PORT [29502]
#   BATCH_SIZE      [512] per GPU (8 x 512 = 4096 images per step)
#   EPOCHS          [60]  INIT_IMAGES [100000]  INIT_ITERS [20]
#   CKPT            export: checkpoint [$OUT/checkpoint-last.pth]
#   PYTHON [python]  TORCHRUN [torchrun]
#   DRY_RUN=1       print the commands without running them
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=${DATA:-/data}
OUT=${OUT:-runs/codebook}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29502}
BATCH_SIZE=${BATCH_SIZE:-512}
EPOCHS=${EPOCHS:-60}
INIT_IMAGES=${INIT_IMAGES:-100000}
INIT_ITERS=${INIT_ITERS:-20}
PYTHON=${PYTHON:-python}
TORCHRUN=${TORCHRUN:-torchrun}
DRY_RUN=${DRY_RUN:-0}
MARKS=$DATA/.pixellm_done

run() {
  echo "+ $*"
  [[ $DRY_RUN == 1 ]] || "$@"
}

prepare() {
  if [[ -f $MARKS/imagenet256 ]]; then
    echo "[skip] imagenet256 (done $(cat "$MARKS/imagenet256"); delete $MARKS/imagenet256 to redo)"
    return 0
  fi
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
}

train() {
  local total=$((NPROC_PER_NODE * NNODES * BATCH_SIZE))
  echo "[train] node $NODE_RANK of $NNODES, $NPROC_PER_NODE GPUs per node x batch $BATCH_SIZE = $total images per step"
  local launch
  if [[ $NNODES == 1 ]]; then
    launch=("$TORCHRUN" --standalone --nproc_per_node "$NPROC_PER_NODE")
  else
    launch=("$TORCHRUN" --nnodes "$NNODES" --node_rank "$NODE_RANK" --nproc_per_node "$NPROC_PER_NODE"
            --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
  fi
  run "${launch[@]}" train/codebook/train.py --data_path "$DATA/imagenet256" --output_dir "$OUT" \
    --batch_size "$BATCH_SIZE" --epochs "$EPOCHS" --init_images "$INIT_IMAGES" --init_iters "$INIT_ITERS" "$@"
}

export_codebooks() {
  local ckpt=${CKPT:-$OUT/checkpoint-last.pth}
  echo "[export] $ckpt -> $OUT/codebooks.safetensors"
  run "$PYTHON" train/codebook/export.py --ckpt "$ckpt" --out "$OUT/codebooks.safetensors"
  echo "train the models on them: CODEBOOKS=$OUT/codebooks.safetensors bash train/ar/run.sh ... / train/jit_h/run.sh ..."
}

evaluate() {
  echo "[eval] $OUT/codebooks.safetensors on $DATA/imagenet256/val256"
  run "$PYTHON" train/codebook/evaluate.py --codebooks "$OUT/codebooks.safetensors" --data_path "$DATA/imagenet256" \
    --split val
}

cmd=${1:-}
shift || true
[[ ${1:-} == -- ]] && shift
case $cmd in
  prepare) prepare ;;
  train) train "$@" ;;
  export) export_codebooks ;;
  eval) evaluate ;;
  all)
    [[ $NNODES == 1 ]] || { echo "'all' runs on one node; for several nodes use prepare, then train on every node" >&2; exit 1; }
    prepare
    train "$@"
    export_codebooks
    evaluate
    ;;
  *) sed -n '2,26p' "$0"; exit 1 ;;
esac
