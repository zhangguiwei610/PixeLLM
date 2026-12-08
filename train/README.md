# Training

This directory holds the training code. Each subdirectory has a launcher, `run.sh`:
- `run.sh all` runs every step of that training; `run.sh <step>` runs one step.
- Finished data steps are skipped on a rerun, and training resumes from the last checkpoint.
- `DRY_RUN=1` prints the commands without running them.
- The header of each `run.sh` lists all of its settings (environment variables).

| Directory | Trains | Details |
|---|---|---|
| `train/codebook/` | the 4 Haar-band codebooks, on ImageNet-1k | [`codebook/README.md`](codebook/README.md) |
| `train/ar/` | a class-conditional PixeLLM-AR, on ImageNet-1k (megatron-swift) | [`ar/README.md`](ar/README.md) |
| `train/jit_h/` | a 256×256 class-conditional decoder (JiT-H/16), on ImageNet-1k | [`jit_h/README.md`](jit_h/README.md) |
| `train/jit_h512/` | a 512×512 decoder (JiT-H/32): class-conditional on ImageNet-1k (`MODE=imagenet`), or without class input on (image, prompt) pairs (`MODE=t2i`) | [`jit_h512/README.md`](jit_h512/README.md) |
| `train/t2i/` | a text-conditional PixeLLM-AR and a 512×512 decoder without class input, on (image, prompt) pairs | [`t2i/README.md`](t2i/README.md) |
| `train/data/` | data preparation, called by the launchers | |

```bash
IMAGENET=/data/ILSVRC2012 DATA=/data bash train/codebook/run.sh all
IMAGENET=/data/ILSVRC2012 DATA=/data bash train/ar/run.sh all
IMAGENET=/data/ILSVRC2012 DATA=/data JIT_H_OFFICIAL=jit-h-16/checkpoint-last.pth bash train/jit_h/run.sh all
MODE=imagenet IMAGENET=/data/ILSVRC2012 DATA=/data JIT_H32_OFFICIAL=jit-h-32/checkpoint-last.pth \
    bash train/jit_h512/run.sh all
CAPTIONS=/data/pairs/captions.jsonl IMAGE_ROOT=/data/pairs AR_CKPT=<Megatron checkpoint> DEC_INIT=<decoder directory> \
    bash train/t2i/run.sh all
```

**Codebooks.** Every launcher takes `CODEBOOKS=<file written by train/codebook/>`. The default is the codebooks
stored in `weights/PixeLLM-JiT-H`.

**Using the results.** Every training ends with an export into the format of `weights/`:
- an AR export loads with `pixellm.ar.load_ar`;
- a decoder export loads with `pixellm.jit_h.load_decoder`.

So `scripts/` can use them directly.

**ImageNet data.** `train/data/prepare_imagenet.py` reads the ILSVRC2012 folder layout (`IMAGENET=...`), or the
Hugging Face `imagenet-1k` parquet files (`HF_PARQUET=...`).
