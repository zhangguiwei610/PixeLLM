# PixeLLM codebooks: training

The image codes of PixeLLM come from 4 codebooks, one per Haar band (LL, LH, HL, HH), with 16,384 entries of 768
dimensions each. An image is turned into its 256 codes as follows:

1. The 256×256 image in [-1, 1] is split into 16×16 pixel patches (768-d vectors, `F.unfold` order).
2. A one-level orthonormal Haar transform over the 16×16 patch grid gives 4 bands of 8×8 vectors.
3. Each vector is replaced by the index of its nearest entry (L2) in the codebook of its band.

PixeLLM-AR writes these codes, and PixeLLM-JiT-H looks them up again as its context. Both trainings use the codebooks
frozen: by default the codebooks of `weights/PixeLLM-JiT-H`, or a codebook file of this directory with
`CODEBOOKS=...`.

## Launcher

`train/codebook/run.sh` runs all steps. Finished data preparation is skipped on a rerun, training resumes from
`checkpoint-last.pth`, and `DRY_RUN=1` prints the commands only:

```bash
IMAGENET=/data/ILSVRC2012 DATA=/data bash train/codebook/run.sh all      # data, training, export, evaluation
CODEBOOKS=runs/codebook/codebooks.safetensors DATA=/data bash train/ar/run.sh all
CODEBOOKS=runs/codebook/codebooks.safetensors DATA=/data JIT_H_OFFICIAL=jit-h-16/checkpoint-last.pth \
    bash train/jit_h/run.sh all
```

Settings:
- `DATA` (data root, shared with the two other launchers) and `OUT` (default `runs/codebook`).
- `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`.
- `BATCH_SIZE` (per GPU), `EPOCHS`, `INIT_IMAGES`, `INIT_ITERS`, and `CKPT` (export).

Arguments after `train --` are passed on to `train.py`.

## Steps

Commands are run from the repository root.

**1. Data.** ImageNet as 256×256 center crops in uint8 shards (see [`../README.md`](../README.md)):

```bash
python train/data/prepare_imagenet.py --imagenet /data/ILSVRC2012 --out data/imagenet256
```

**2. Training** on one node with 8 GPUs (4,096 images per step):

```bash
torchrun --standalone --nproc_per_node 8 train/codebook/train.py --data_path data/imagenet256 --output_dir runs/codebook
```

- The initialization runs first, then the online phase.
- `checkpoint-last.pth` is written after the initialization and after every epoch, and `checkpoint-ep{N}.pth` every
  10 epochs. Rerunning the command resumes from `checkpoint-last.pth`.
- `log.jsonl` records, per band:
  - the share of entries used by the logged batch;
  - the perplexity divided by K;
  - the relative quantization error ‖x − q‖² / ‖x‖²;
  - the number of replaced entries.

**3. Export** of the 4 codebooks into one file (keys `LL`, `LH`, `HL`, `HH`). This file is the `CODEBOOKS` input of
`train/ar/run.sh` and `train/jit_h/run.sh`:

```bash
python train/codebook/export.py --ckpt runs/codebook/checkpoint-last.pth --out runs/codebook/codebooks.safetensors
```

**4. Evaluation** on the validation images (usage, perplexity / K, relative error per band). `--codebooks` also
accepts `weights/PixeLLM-JiT-H/model.safetensors`, for comparison with the released codebooks:

```bash
python train/codebook/evaluate.py --codebooks runs/codebook/codebooks.safetensors --data_path data/imagenet256 --split val
```

**Memory and speed.**
- The initialization holds the band vectors of the 100,000 images on the GPUs: about 79 GB in total, split over the
  GPUs (about 10 GB each on 8 GPUs). With fewer GPUs, lower `--init_images`.
- A short run on 4 GPUs with 96 GB each processed about 5,000 images/s in the online phase.

## Files

```
vq.py        patches -> Haar band vectors, EMA codebook (k-means init, EMA update, replacement), statistics
train.py     torchrun trainer (initialization + online phase), resumes from <output_dir>/checkpoint-last.pth
export.py    checkpoint -> codebooks.safetensors (LL, LH, HL, HH)
evaluate.py  usage / perplexity / relative error of a codebook file on <split>256 images
run.sh       all steps in one script (prepare / train / export / eval / all)
```
