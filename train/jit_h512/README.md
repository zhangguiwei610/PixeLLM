# PixeLLM 512×512 decoder: training

`train/jit_h512/run.sh` trains a JiT-H/32 decoder that renders the 256 PixeLLM codes at 512×512. The codes are
computed on the 256×256 version of each image, as for the 256 decoder.

| | `MODE=imagenet` | `MODE=t2i` |
|---|---|---|
| Data | ImageNet-1k train | (image, prompt) pairs, see [`../t2i/README.md`](../t2i/README.md) |
| Initial weights | the official JiT-H/32 512×512 checkpoint (`JIT_H32_OFFICIAL`) | a decoder directory (`INIT`) |
| Class input | yes | none |
| Guidance at inference | on the class | on the codes (learned null context) |
| Used by | class-conditional 512 generation | `scripts/t2i.py` |

## Launch

```bash
pip install -r train/jit_h/requirements.txt
MODE=imagenet IMAGENET=/data/ILSVRC2012 DATA=/data JIT_H32_OFFICIAL=jit-h-32/checkpoint-last.pth \
    bash train/jit_h512/run.sh all
MODE=t2i CAPTIONS=/data/pairs/captions.jsonl IMAGE_ROOT=/data/pairs DATA=/data INIT=<decoder directory> \
    bash train/jit_h512/run.sh all
bash train/jit_h512/run.sh prepare | train | export      # single steps (with the same settings)
```

`JIT_H32_OFFICIAL` is `jit-h-32/checkpoint-last.pth` of the JiT pre-trained models linked in the
[JiT README](https://github.com/LTH14/JiT).

Settings:
- `MODE` (`imagenet` or `t2i`), `DATA`, `T2I_DATA`, `OUT`.
- `INIT`: the initial weights of `MODE=t2i`, a directory with `config.json` + `model.safetensors`.
- `CODEBOOKS`: a codebook file of `train/codebook/`; by default the codebooks of `weights/PixeLLM-JiT-H`.
- `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`.
- `BATCH_SIZE` (per GPU), `EPOCHS`, and `CKPT` / `EMA` (export).

Arguments after `train --` are passed on to `train.py`.

**Outputs.**
- `checkpoint-last.pth` after every epoch and `checkpoint-ep{N}.pth` every 5 epochs, in the training directory. Each
  holds the weights, the two EMAs and the optimizer state. Rerunning `train` resumes from `checkpoint-last.pth`.
- The loss goes to `log.jsonl`.
- `export` writes `config.json` + `model.safetensors`, which `pixellm.jit_h.load_decoder` reads. A `MODE=t2i` export is
  the `--decoder` of `scripts/t2i.py`.

**Memory.** With 256 images per GPU (total batch 2048 on 8 GPUs), training needs about 260 GB per GPU. With smaller
GPUs, use more of them to keep the total batch, or lower `--batch_size` together with `--lr`.

## Files

```
model.py               training network + online code encoder of the 256 images; parameter names of pixellm/jit_h.py
init_from_official.py  official JiT-H/32 weights + codebooks -> initial checkpoint (MODE=imagenet)
train.py               torchrun trainer for both modes, resumes from <output_dir>/checkpoint-last.pth
export.py              checkpoint (live weights or an EMA) -> config.json + model.safetensors
run.sh                 all steps in one script (prepare / train / export / all)
```
