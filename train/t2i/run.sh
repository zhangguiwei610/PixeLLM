#!/usr/bin/env bash
# Launcher for text-to-image training (train/t2i/README.md): a text-conditional PixeLLM-AR from the weights of AR_CKPT,
# and a 512x512 decoder without class input (train/jit_h512/, MODE=t2i) from DEC_INIT.
#
#   CAPTIONS=/path/data/captions.jsonl IMAGE_ROOT=/path/data AR_CKPT=runs/ar/checkpoint-<step> \
#       bash train/t2i/run.sh all
#   bash train/t2i/run.sh data | ar_prepare | ar_train [-- <extra megatron sft args>] | ar_export | decoder
#
# Steps:
#   data        (image, prompt) pairs -> 256 crops + prompts + 512 crops (train/data/prepare_t2i.py)
#   ar_prepare  codes of the 256 crops (one view per image) -> JSONL with a held-out validation part
#   ar_train    text-conditional training of PixeLLM-AR from AR_CKPT (weights only; new optimizer and schedule)
#   ar_export   last checkpoint (or STEP=<step>) -> Hugging Face format, $OUT/ar/hf-<step>
#   decoder     MODE=t2i of train/jit_h512/run.sh (train + export to $OUT/jit_h512/export)
# Then: python scripts/t2i.py --ar $OUT/ar/hf-<step> --decoder $OUT/jit_h512/export --prompt "..." --out t2i_out
#
# Settings (environment variables) [default]:
#   CAPTIONS, IMAGE_ROOT   JSONL of {"image": <path>, "prompt": <text>} and the base of its relative image paths
#   DATA            [/data] root of models/ (the initial AR model of train/ar/run.sh) and of the default T2I_DATA
#   T2I_DATA        [$DATA/t2i] prepared data; T2I_CODES [$T2I_DATA/codes]; T2I_JSONL [$T2I_DATA/jsonl]
#   AR_CKPT         Megatron checkpoint in the format of train/ar/ (initial AR weights), e.g. runs/ar/checkpoint-<step>
#   AR_INIT         [$DATA/models/pixellm-ar-init] the initial model of train/ar/run.sh (model structure and tokenizer)
#   CODEBOOKS       codebook file of train/codebook/export.py [the codebooks of weights/PixeLLM-JiT-H]; must be the
#                   codebooks of AR_CKPT and of the decoder
#   DEC_INIT        [runs/jit_h512/export] initial decoder weights, a decoder directory of train/jit_h512/
#   OUT             [runs/t2i] ar/ (checkpoints, hf-<step>), jit_h512/
#   NPROC_PER_NODE [8]  NNODES [1]  NODE_RANK [0]  MASTER_ADDR [127.0.0.1]  MASTER_PORT [29504]  MICRO_BATCH [32]
#   STEP            ar_export: checkpoint step [the last one]
#   PYTHON [python]  TORCHRUN [torchrun]  MEGATRON [megatron]   DRY_RUN=1: print the commands only
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA=${DATA:-/data}
T2I_DATA=${T2I_DATA:-$DATA/t2i}
T2I_CODES=${T2I_CODES:-$T2I_DATA/codes}
T2I_JSONL=${T2I_JSONL:-$T2I_DATA/jsonl}
AR_INIT=${AR_INIT:-$DATA/models/pixellm-ar-init}
DEC_INIT=${DEC_INIT:-runs/jit_h512/export}
OUT=${OUT:-runs/t2i}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29504}
MICRO_BATCH=${MICRO_BATCH:-32}
PYTHON=${PYTHON:-python}
TORCHRUN=${TORCHRUN:-torchrun}
MEGATRON=${MEGATRON:-megatron}
DRY_RUN=${DRY_RUN:-0}
MARKS=$T2I_DATA/.pixellm_done

run() {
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

data() {
  if [[ ! -f $MARKS/t2i ]]; then
    [[ -n ${CAPTIONS:-} ]] || { echo "set CAPTIONS to the JSONL of {\"image\", \"prompt\"} pairs" >&2; exit 1; }
  fi
  step t2i "$PYTHON" train/data/prepare_t2i.py --captions "${CAPTIONS:-}" --image_root "${IMAGE_ROOT:-}" --out "$T2I_DATA"
}

ar_prepare() {
  local books=$T2I_CODES/codebooks.safetensors
  if [[ -n ${CODEBOOKS:-} ]]; then
    step t2i_codebooks install -D -m 644 "$CODEBOOKS" "$books"
  else
    step t2i_codebooks "$PYTHON" train/ar/export_codebook.py --decoder weights/PixeLLM-JiT-H --out "$books"
  fi
  step t2i_codes "$TORCHRUN" --standalone --nproc_per_node "$NPROC_PER_NODE" train/ar/encode_codes.py \
    --codebooks "$books" --data "$T2I_DATA" --split t2i --out "$T2I_CODES"
  step t2i_jsonl "$PYTHON" train/t2i/build_jsonl.py --codes "$T2I_CODES" --data "$T2I_DATA" --out "$T2I_JSONL"
}

ar_train() {
  [[ -n ${AR_CKPT:-} ]] || { echo "set AR_CKPT to a Megatron checkpoint of train/ar/run.sh (runs/ar/checkpoint-<step>)" >&2; exit 1; }
  echo "[ar_train] from $AR_CKPT: node $NODE_RANK of $NNODES, $NPROC_PER_NODE GPUs per node, global batch 512"
  run "$PYTHON" train/ar/train.py --model "$AR_INIT" --train "$T2I_JSONL/train.jsonl" --val "$T2I_JSONL/val.jsonl" \
    --output_dir "$OUT/ar" --nproc_per_node "$NPROC_PER_NODE" --nnodes "$NNODES" --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" --micro_batch_size "$MICRO_BATCH" --megatron "$MEGATRON" \
    -- --mcore_model "$AR_CKPT" --finetune true --no_load_optim true --no_load_rng true --load_args false \
    --eval_iters 5 "$@"
}

ar_export() {
  local step=${STEP:-}
  if [[ -z $step ]]; then
    step=$( { find "$OUT/ar" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null || true; } | sed 's/.*checkpoint-//' | sort -n | tail -n 1)
    if [[ -z $step ]]; then
      [[ $DRY_RUN == 1 ]] && step='<step>' || { echo "no checkpoint-* in $OUT/ar" >&2; return 1; }
    fi
  fi
  echo "[ar_export] $OUT/ar/checkpoint-$step -> $OUT/ar/hf-$step"
  run "$MEGATRON" export --model "$AR_INIT" --model_type qwen3_5 --template qwen3_5 \
    --mcore_model "$OUT/ar/checkpoint-$step" --to_hf true --output_dir "$OUT/ar/hf-$step" --torch_dtype bfloat16 \
    --custom_register_path train/ar/fix_dist_ckpt_validate.py --attention_backend unfused \
    --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 --padding_free false --tuner_type full
}

decoder() {
  run env MODE=t2i DATA="$DATA" T2I_DATA="$T2I_DATA" INIT="$DEC_INIT" OUT="$OUT/jit_h512" \
    NPROC_PER_NODE="$NPROC_PER_NODE" NNODES="$NNODES" NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" \
    PYTHON="$PYTHON" TORCHRUN="$TORCHRUN" DRY_RUN="$DRY_RUN" bash train/jit_h512/run.sh all
}

cmd=${1:-}
shift || true
[[ ${1:-} == -- ]] && shift
case $cmd in
  data) data ;;
  ar_prepare) ar_prepare ;;
  ar_train) ar_train "$@" ;;
  ar_export) ar_export ;;
  decoder) decoder ;;
  all)
    [[ $NNODES == 1 ]] || { echo "'all' runs on one node; for several nodes run the steps separately" >&2; exit 1; }
    data
    ar_prepare
    ar_train "$@"
    ar_export
    decoder
    echo "text-to-image: python scripts/t2i.py --ar $OUT/ar/hf-<step> --decoder $OUT/jit_h512/export --prompt \"...\" --out t2i_out"
    ;;
  *) sed -n '2,33p' "$0"; exit 1 ;;
esac
