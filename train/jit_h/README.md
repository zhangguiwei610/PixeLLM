# PixeLLM-JiT-H: training

`train/jit_h/run.sh` trains a 256×256 class-conditional decoder (JiT-H/16) on ImageNet-1k. Each training image is
encoded online into its 4 × 64 codes with the frozen codebooks; the codes become the 256 context tokens of the network,
and the loss is the flow-matching loss of [JiT](https://github.com/LTH14/JiT). The initial weights are the official
JiT-H/16 256×256 checkpoint (`JIT_H_OFFICIAL`).

`export.py` writes `config.json` + `model.safetensors`, which `pixellm.jit_h.load_decoder`, `scripts/demo.py --decoder`
and `scripts/decode_fid.py --decoder` read directly.

## Files

```
model.py               training network (JiT dropout, fp32 attention) + online code encoder; parameter names of pixellm/jit_h.py
init_from_official.py  official JiT-H/16 weights + PixeLLM-JiT-H codebooks -> initial checkpoint
train.py               torchrun trainer, resumes from <output_dir>/checkpoint-last.pth
export.py              checkpoint (live weights or an EMA) -> config.json + model.safetensors
run.sh                 all steps in one script (prepare / train / export / all)
```

## Launcher

`train/jit_h/run.sh` runs the steps below (data, initial checkpoint, training, export); finished preparation steps are
skipped on a rerun, training resumes from `checkpoint-last.pth`, and `DRY_RUN=1` prints the commands only:

```bash
IMAGENET=/data/ILSVRC2012 DATA=/data JIT_H_OFFICIAL=jit-h-16/checkpoint-last.pth bash train/jit_h/run.sh all
DATA=/data bash train/jit_h/run.sh train            # or prepare / export separately
```

Settings: `DATA` (data root), `JIT_H_OFFICIAL` (official checkpoint, SHA-256 checked), `OUT` (default `runs/jit_h`),
`NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `BATCH_SIZE` (per GPU), `EPOCHS`, `CKPT` and
`EMA` (export), `CODEBOOKS` (codebook file of `train/codebook/`; default: the codebooks of `weights/PixeLLM-JiT-H`).
Arguments after `train --` are passed on to `train.py`.

## Steps

Commands are run from the repository root.

```bash
pip install -r train/jit_h/requirements.txt
```

**1. Data.** ImageNet train as 256×256 center crops (ADM) in uint8 shards, `<data>/train256/<name>.npy`
(`[N, 256, 256, 3]`) + `<name>_labels.npy`:

```bash
python train/data/prepare_imagenet.py --imagenet /data/ILSVRC2012 --out data/imagenet256
```

**2. Official JiT-H/16 weights.** Download `jit-h-16/checkpoint-last.pth` (256×256 model) from the
[JiT pre-trained models](https://www.dropbox.com/scl/fo/3ken1avtsd81ip67b9qpi/AK218ZNvXKSv74igVvht4PQ?rlkey=14gjrblmljewpl6ygxzlr3njm&st=ffkl77al&dl=0)
linked in the JiT README (SHA-256 `f89a34c373fce0d5189fad4c8802119028837be94634e535794308ccbcfe2039`); the other
models of that folder are not needed.

**3. Initial checkpoint.** The official network plus the code-context modules; the codebooks come from the released
weights and stay frozen.

```bash
python train/jit_h/init_from_official.py --official jit-h-16/checkpoint-last.pth \
    --codebooks weights/PixeLLM-JiT-H/model.safetensors --out runs/jit_h/init.pth
```


**4. Training** on one node with 8 GPUs (total batch 1024):

```bash
torchrun --standalone --nproc_per_node 8 train/jit_h/train.py --data_path data/imagenet256 \
    --init runs/jit_h/init.pth --output_dir runs/jit_h/train
```

`checkpoint-last.pth` is written after every epoch and `checkpoint-ep{N}.pth` every 10 epochs; both hold the
weights, the two EMAs and the optimizer state. Rerunning the same command resumes from `checkpoint-last.pth`. The
loss is logged to `runs/jit_h/train/log.jsonl`.

**5. Export** (default: the EMA with decay 0.9996):

```bash
python train/jit_h/export.py --ckpt runs/jit_h/train/checkpoint-ep40.pth --ema 2 --out runs/jit_h/export
python scripts/demo.py --ar weights/PixeLLM-AR --decoder runs/jit_h/export --classes 207,360 --per_class 4 --out demo
```

**Memory and speed.** A short run on 4 GPUs with 96 GB each (`--batch_size 32`) used 84 GB per GPU and processed
about 240 images/s. The default `--batch_size 128` needs proportionally more memory per GPU; with smaller GPUs, use
more GPUs to keep the total batch at 1024 (the learning rate follows the total batch through `--blr`).
