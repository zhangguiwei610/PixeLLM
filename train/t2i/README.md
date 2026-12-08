# PixeLLM text-to-image: training

`train/t2i/run.sh` trains the two text-to-image models from (image, prompt) pairs:
- a text-conditional PixeLLM-AR, which writes the 256 codes of an image from its prompt;
- a 512×512 decoder without class input (`MODE=t2i` of [`../jit_h512/`](../jit_h512/README.md)).

## Data

The input is a JSONL file with one (image, prompt) pair per line. The image path is absolute or relative to
`IMAGE_ROOT`:

```
{"image": "images/000000.png", "prompt": "a photo of two red apples on a wooden table"}
{"image": "images/000001.png", "prompt": "..."}
```

Pairs whose line index is a multiple of 1024 are held out of the AR training; their loss is logged as validation loss.

## Launch

Run it in the megatron-swift environment of `train/ar/requirements.txt`, or set `PYTHON`, `TORCHRUN` and `MEGATRON`:

```bash
CAPTIONS=/data/pairs/captions.jsonl IMAGE_ROOT=/data/pairs AR_CKPT=<Megatron checkpoint> \
    DEC_INIT=<decoder directory> bash train/t2i/run.sh all
bash train/t2i/run.sh data | ar_prepare | ar_train | ar_export | decoder      # single steps
```

| Step | Does |
|---|---|
| `data` | pairs → 256×256 crops with their prompts + 512×512 crops (`train/data/prepare_t2i.py`) |
| `ar_prepare` | codes of the 256 crops → `train.jsonl` / `val.jsonl` |
| `ar_train` | AR training with `train/ar/train.py`, from the weights of `AR_CKPT` (new optimizer and schedule) |
| `ar_export` | last checkpoint (or `STEP=<step>`) → Hugging Face format, `$OUT/ar/hf-<step>` |
| `decoder` | `MODE=t2i` of `train/jit_h512/run.sh` from `DEC_INIT`: training and export to `$OUT/jit_h512/export` |

Settings:
- **Data**: `CAPTIONS`, `IMAGE_ROOT`, `T2I_DATA` (prepared data, default `$DATA/t2i`).
- **Initial weights**:
  - `AR_CKPT`: a Megatron checkpoint in the format of `train/ar/`.
  - `AR_INIT`: the initial model of `train/ar/run.sh` (model structure and tokenizer).
  - `DEC_INIT`: a decoder directory (`config.json` + `model.safetensors`) of `train/jit_h512/`.
- **Codebooks**: `CODEBOOKS`; they must be those of `AR_CKPT` and `DEC_INIT`.
- **Output**: `OUT` (default `runs/t2i`).
- **GPUs and batch**: `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `MICRO_BATCH`.

The two exports are the `--ar` and `--decoder` of `scripts/t2i.py`:

```bash
python scripts/t2i.py --ar runs/t2i/ar/hf-<step> --decoder runs/t2i/jit_h512/export \
    --prompt "a photo of two red apples on a wooden table" --out t2i_out
```

## Files

```
train/data/prepare_t2i.py   (image, prompt) pairs -> 256 crops + prompts + 512 crops
train/t2i/build_jsonl.py    codes + prompts -> ms-swift JSONL (train / held-out validation)
train/t2i/run.sh            all steps in one script (data / ar_prepare / ar_train / ar_export / decoder / all)
```
