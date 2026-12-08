#!/usr/bin/env bash
# Launcher for PixeLLM-AR training: the steps of train/ar/README.md in one script.
#
#   IMAGENET=/data/ILSVRC2012 bash train/ar/run.sh all       # one node: prepare + train + export of the last checkpoint
#   IMAGENET=/data/ILSVRC2012 bash train/ar/run.sh prepare   # data, codes, JSONL, initial model, template check
#   bash train/ar/run.sh train [-- <extra megatron sft args>] # on every node (see NNODES / NODE_RANK / MASTER_ADDR)
#   bash train/ar/run.sh export                               # last checkpoint (or STEP=<step>) -> Hugging Face format
#
# Settings (environment variables) [default]:
#   IMAGENET        ILSVRC2012 folder layout <IMAGENET>/{train,val}/<wnid>/*.JPEG   (or HF_PARQUET: directory of the
#   HF_PARQUET      Hugging Face imagenet-1k parquet files); needed by `prepare` unless the data step is done
#   DATA            [/data] root of imagenet256/, codes/, jsonl/, models/
#   BASE            [$DATA/models/Qwen3.5-4B] local Qwen3.5-4B; downloaded (pinned revision) if missing
#   OUT             [runs/ar] Megatron checkpoints (relative paths are relative to the repository root)
#   CODEBOOKS       codebook file of train/codebook/export.py [the codebooks of weights/PixeLLM-JiT-H]
#   NPROC_PER_NODE  [8]   NNODES [1]   NODE_RANK [0]   MASTER_ADDR [127.0.0.1]   MASTER_PORT [29500]
#   MICRO_BATCH     [32]  micro batch per GPU; the global batch stays 512 (gradient accumulation fills the rest)
#   STEP            export: checkpoint step [the last one in $OUT]
#   PYTHON [python]  TORCHRUN [torchrun]  MEGATRON [megatron]  HF [hf]   (the megatron-swift environment of
#                   train/ar/requirements.txt)
#   DRY_RUN=1       print the commands without running them
# Every finished preparation step writes a marker $DATA/.pixellm_done/<step>; reruns skip marked steps (delete a
# marker to redo that step). Training resumes from the checkpoints in $OUT when started again.
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=${DATA:-/data}
BASE=${BASE:-$DATA/models/Qwen3.5-4B}
INIT=${INIT:-$DATA/models/pixellm-ar-init}
OUT=${OUT:-runs/ar}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
MICRO_BATCH=${MICRO_BATCH:-32}
PYTHON=${PYTHON:-python}
TORCHRUN=${TORCHRUN:-torchrun}
MEGATRON=${MEGATRON:-megatron}
HF=${HF:-hf}
DRY_RUN=${DRY_RUN:-0}
QWEN_REPO=Qwen/Qwen3.5-4B
QWEN_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
MARKS=$DATA/.pixellm_done

run() {  # print and run a command (print only with DRY_RUN=1)
  echo "+ $*"
  [[ $DRY_RUN == 1 ]] || "$@"
}

step() {  # step <name> <command...>: run once, then leave a marker
  local name=$1
  shift
  if [[ -f $MARKS/$name ]]; then
    echo "[skip] $name (done $(cat "$MARKS/$name"); delete $MARKS/$name to redo)"
    return 0
  fi
  echo "[step] $name"
  run "$@"
  if [[ $DRY_RUN != 1 ]]; then
    mkdir -p "$MARKS"
    date -u +%FT%TZ > "$MARKS/$name"
  fi
}

image_source() {  # sets SRC=(--hf_parquet DIR | --imagenet DIR)
  if [[ -n ${HF_PARQUET:-} ]]; then
    SRC=(--hf_parquet "$HF_PARQUET")
  elif [[ -n ${IMAGENET:-} ]]; then
    SRC=(--imagenet "$IMAGENET")
  else
    echo "set IMAGENET (ILSVRC2012 folder layout) or HF_PARQUET (imagenet-1k parquet files)" >&2
    exit 1
  fi
}

prepare() {
  if [[ -f $MARKS/imagenet256 ]]; then
    step imagenet256 true
  else
    image_source
    step imagenet256 "$PYTHON" train/data/prepare_imagenet.py "${SRC[@]}" --out "$DATA/imagenet256"
  fi
  local target=$DATA/codes/codebooks.safetensors
  if [[ -n ${CODEBOOKS:-} ]]; then  # codebooks of train/codebook/
    if [[ -f $MARKS/ar_codebooks && -f $target ]] && ! cmp -s "$CODEBOOKS" "$target"; then
      echo "$target differs from CODEBOOKS=$CODEBOOKS: the codes and JSONL were made with other codebooks;" \
        "delete $MARKS/ar_codebooks, $MARKS/ar_codes_* and $MARKS/ar_jsonl_* (or use another DATA) and rerun" >&2
      exit 1
    fi
    step ar_codebooks install -D -m 644 "$CODEBOOKS" "$target"
  else  # the codebooks of the released PixeLLM-JiT-H
    step ar_codebooks "$PYTHON" train/ar/export_codebook.py --decoder weights/PixeLLM-JiT-H --out "$target"
  fi
  step ar_codes_train "$TORCHRUN" --standalone --nproc_per_node "$NPROC_PER_NODE" train/ar/encode_codes.py \
    --codebooks "$DATA/codes/codebooks.safetensors" --data "$DATA/imagenet256" --split train --tencrop --out "$DATA/codes"
  step ar_codes_val "$TORCHRUN" --standalone --nproc_per_node "$NPROC_PER_NODE" train/ar/encode_codes.py \
    --codebooks "$DATA/codes/codebooks.safetensors" --data "$DATA/imagenet256" --split val --out "$DATA/codes"
  step ar_jsonl_train "$PYTHON" train/ar/build_jsonl.py --codes "$DATA/codes" --split train --tencrop \
    --out "$DATA/jsonl/train.jsonl"
  step ar_jsonl_val "$PYTHON" train/ar/build_jsonl.py --codes "$DATA/codes" --split val --out "$DATA/jsonl/val.jsonl"
  if [[ ! -f $BASE/config.json ]]; then
    step ar_base_download "$HF" download "$QWEN_REPO" --revision "$QWEN_REVISION" --local-dir "$BASE"
  fi
  step ar_init_model "$PYTHON" train/ar/prepare_model.py --base "$BASE" --out "$INIT"
  step ar_template_check "$PYTHON" train/ar/verify_template.py --model "$INIT" --jsonl "$DATA/jsonl/val.jsonl"
}

train() {
  echo "[train] node $NODE_RANK of $NNODES, $NPROC_PER_NODE GPUs per node, micro batch $MICRO_BATCH, global batch 512"
  run "$PYTHON" train/ar/train.py --model "$INIT" --train "$DATA/jsonl/train.jsonl" --val "$DATA/jsonl/val.jsonl" \
    --output_dir "$OUT" --nproc_per_node "$NPROC_PER_NODE" --nnodes "$NNODES" --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" --micro_batch_size "$MICRO_BATCH" \
    --megatron "$MEGATRON" ${1+-- "$@"}
}

export_hf() {
  local step=${STEP:-}
  if [[ -z $step ]]; then
    step=$( { find "$OUT" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null || true; } | sed 's/.*checkpoint-//' | sort -n | tail -n 1)
    if [[ -z $step ]]; then
      [[ $DRY_RUN == 1 ]] && step='<step>' || { echo "no checkpoint-* in $OUT" >&2; return 1; }
    fi
  fi
  echo "[export] $OUT/checkpoint-$step -> $OUT/hf-$step"
  run "$MEGATRON" export --model "$INIT" --model_type qwen3_5 --template qwen3_5 \
    --mcore_model "$OUT/checkpoint-$step" --to_hf true --output_dir "$OUT/hf-$step" --torch_dtype bfloat16 \
    --custom_register_path train/ar/fix_dist_ckpt_validate.py --attention_backend unfused \
    --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 --padding_free false --tuner_type full
  echo "load it with pixellm.ar.load_ar('$OUT/hf-$step') or scripts/demo.py --ar $OUT/hf-$step"
}

cmd=${1:-}
shift || true
[[ ${1:-} == -- ]] && shift
case $cmd in
  prepare) prepare ;;
  train) train "$@" ;;
  export) export_hf ;;
  all)
    [[ $NNODES == 1 ]] || { echo "'all' runs on one node; for several nodes use prepare, then train on every node" >&2; exit 1; }
    prepare
    train "$@"
    export_hf
    ;;
  *) sed -n '2,25p' "$0"; exit 1 ;;
esac
