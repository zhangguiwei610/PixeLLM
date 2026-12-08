# PixeLLM-AR: training

`train/ar/run.sh` trains a class-conditional PixeLLM-AR on ImageNet-1k with megatron-swift. The model reads
`<|im_start|>user\n{class name}<|im_end|>\n<|im_start|>assistant\n` and writes the 256 code tokens of the image
(LL₀ LH₀ HL₀ HH₀ LL₁ …, see the main README) followed by `<|im_end|>\n`.

## Environment

```bash
pip install -r train/ar/requirements.txt   # megatron-swift: ms-swift 4.4.2, megatron-core 0.18.2, Transformer Engine 2.16.1
```

`transformer-engine[pytorch]` builds its PyTorch extension against the installed torch and needs the CUDA toolkit,
cuDNN and NCCL headers.

## Launcher

`train/ar/run.sh` runs the steps below; finished preparation steps are skipped on a rerun and `DRY_RUN=1` prints the
commands only. Run it in the megatron-swift environment (or set `PYTHON`, `TORCHRUN`, `MEGATRON`):

```bash
IMAGENET=/data/ILSVRC2012 DATA=/data bash train/ar/run.sh all          # one node: prepare, train, export
IMAGENET=/data/ILSVRC2012 DATA=/data bash train/ar/run.sh prepare      # steps 1-5
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> DATA=/data bash train/ar/run.sh train   # step 6, on every node
DATA=/data bash train/ar/run.sh export                                 # last checkpoint -> runs/ar/hf-<step>
```

Settings: `DATA` (data root), `BASE` (local Qwen3.5-4B, downloaded if missing), `OUT` (checkpoints, default
`runs/ar`), `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `MICRO_BATCH`, `STEP` (export),
`CODEBOOKS` (codebook file of `train/codebook/`; default: the codebooks of `weights/PixeLLM-JiT-H`).
Arguments after `train --` are passed on to `megatron sft`.

## Steps

```bash
# 1. ImageNet -> 256 x 256 center crops (uint8 shards)
python train/data/prepare_imagenet.py --imagenet /data/ILSVRC2012 --out /data/imagenet256

# 2. image codes: 10 views per training image, 1 per validation image
python train/ar/export_codebook.py --decoder weights/PixeLLM-JiT-H --out /data/codes/codebooks.safetensors
torchrun --nproc_per_node 8 train/ar/encode_codes.py --codebooks /data/codes/codebooks.safetensors \
    --data /data/imagenet256 --split train --tencrop --out /data/codes
torchrun --nproc_per_node 8 train/ar/encode_codes.py --codebooks /data/codes/codebooks.safetensors \
    --data /data/imagenet256 --split val --out /data/codes

# 3. JSONL (ms-swift messages format)
python train/ar/build_jsonl.py --codes /data/codes --split train --tencrop --out /data/jsonl/train.jsonl
python train/ar/build_jsonl.py --codes /data/codes --split val --out /data/jsonl/val.jsonl

# 4. initial model
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir /data/models/Qwen3.5-4B
python train/ar/prepare_model.py --base /data/models/Qwen3.5-4B --out /data/models/pixellm-ar-init

# 5. check prompts, targets and prompt dropout through the ms-swift template (CPU)
python train/ar/verify_template.py --model /data/models/pixellm-ar-init --jsonl /data/jsonl/val.jsonl

# 6. train: run on every node (here 2 nodes x 8 GPUs); --dry_run prints the command
python train/ar/train.py --model /data/models/pixellm-ar-init --train /data/jsonl/train.jsonl \
    --val /data/jsonl/val.jsonl --output_dir runs/ar --nnodes 2 --node_rank 0 --master_addr <node 0>
```

The global batch is fixed at 512; with fewer GPUs, gradient accumulation makes up the difference (`--micro_batch_size`
must divide 512 / number of GPUs). Checkpoints are Megatron checkpoints in `runs/ar/checkpoint-<step>`, saved every
5,000 steps.

## Using a checkpoint with `pixellm/ar.py`

Convert a checkpoint to the Hugging Face format:

```bash
megatron export --model /data/models/pixellm-ar-init --model_type qwen3_5 --template qwen3_5 \
    --mcore_model runs/ar/checkpoint-<step> --to_hf true --output_dir runs/ar/hf-<step> --torch_dtype bfloat16 \
    --custom_register_path train/ar/fix_dist_ckpt_validate.py --attention_backend unfused \
    --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 --padding_free false --tuner_type full
```

The exported directory loads with `pixellm.ar.load_ar` like `weights/PixeLLM-AR`.

## Files

```
train/data/prepare_imagenet.py   ImageNet -> 256 x 256 center-crop shards (ADM crop), folder layout or HF parquet
train/ar/export_codebook.py      the 4 frozen codebooks of PixeLLM-JiT-H
train/ar/encode_codes.py         images -> [N, 4, 64] codes (10 training views / validation)
train/ar/build_jsonl.py          codes -> ms-swift JSONL with class-name prompts
train/ar/prepare_model.py        Qwen3.5-4B -> initial model with the code vocabulary
train/ar/verify_template.py      pre-flight check of the training samples through the ms-swift template
train/ar/text_dropout.py         10 % empty-prompt dropout (loaded by ms-swift)
train/ar/fix_dist_ckpt_validate.py  checkpoint-save fix for torch 2.13 + ms-swift 4.4.2 (loaded by ms-swift)
train/ar/train.py                `megatron sft` launcher with the training hyperparameters
train/ar/run.sh                  all steps in one script (prepare / train / export / all)
```
