<h1 align="center">PixeLLM</h1>

<p align="center">
  <b>Pixel-space Autoregressive Image Synthesis via Spectrum Serialization and Flow-based Refinement</b><br>
  Guiwei Zhang, Tianyu Zhang, Yalong Bai, Ying Ba, Zichang Tan, Yang Yang<br>
  <i>NeurIPS 2026</i>
</p>

<p align="center">
  <a href="https://neurips.cc/media/PosterPDFs/NeurIPS%202026/149181.png"><img src="https://img.shields.io/badge/NeurIPS%202026-Poster-6f42c1" alt="Poster"></a>
  <a href="https://huggingface.co/PaperMak1r/PixeLLM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffcc4d" alt="Weights"></a>
</p>

<p align="center">
  <img src="assets/method.jpg" width="95%" alt="PixeLLM: AR draft + flow refinement">
</p>

PixeLLM is an autoregressive image generator that works directly on pixels, without a learned image autoencoder:

1. **AR draft.** An LLM writes the image as a sequence of spectrum tokens. The 256×256 image is cut into 16×16 pixel
   blocks; a one-level Haar transform over the block grid splits them into 4 subbands (LL, LH, HL, HH) of 8×8 blocks,
   and every block is quantized with the 16,384-entry codebook of its subband. The 256 tokens are written position by
   position, LL₀ LH₀ HL₀ HH₀ LL₁ …
2. **Flow refinement.** A JiT-style pixel-space Transformer, conditioned on the draft tokens, renders the final image
   with a flow ODE and classifier-free guidance.

<p align="center">
  <img src="assets/serialization.jpg" width="95%" alt="Image-spectrum serialization">
  <br>
  <sub>Image-spectrum serialization: Haar DWT of the pixel blocks, per-subband quantization and serialization.</sub>
</p>

## Released models and results

| Task | Models | Output | Metric |
|---|---|---|---|
| Class-conditional ImageNet | PixeLLM-AR + PixeLLM-JiT-H | 256×256 | gFID-50K **1.589** ↓ |
| Text-to-image | PixeLLM-T2I-AR + PixeLLM-T2I-JiT-H | 512×512 | GenEval2 Soft-TIFA AM **74.55** ↑ / GM **32.19** ↑ |

- **ImageNet** ([protocol](#gfid-protocol)): AR T 1, min-p 0.02; decoder Heun 50 steps, CFG 3 on t ∈ (0.1, 1]. 50,000
  images (50 per class) against the ImageNet 256×256 reference statistics of JiT (`assets/jit_in256_stats.npz`).
- **GenEval2** ([protocol](#geneval2)): one image per prompt; AR CFG 7, T 1; decoder Heun 50 steps, CFG 5 on the codes.
  Official Soft-TIFA over the 800 prompts.

<p align="center">
  <img src="assets/qualitative.jpg" width="80%" alt="Qualitative comparison">
  <br>
  <sub>Qualitative comparison from the paper on GenEval2 prompts (PixeLLM at 384×384 in this figure; the released
  PixeLLM-T2I generates at 512×512).</sub>
</p>

## Weights

Download the weights into `weights/` (Hugging Face repository [`PaperMak1r/PixeLLM`](https://huggingface.co/PaperMak1r/PixeLLM)):

```bash
hf download PaperMak1r/PixeLLM --local-dir weights
```

Layout:

```
weights/
├── PixeLLM-AR/            # Hugging Face transformers format (model_type qwen3_5), bf16, 9.4 GB
├── PixeLLM-JiT-H/         # config.json + model.safetensors, fp32, 4.0 GB
├── PixeLLM-T2I-AR/        # text-to-image AR, same format as PixeLLM-AR, bf16, 9.4 GB
└── PixeLLM-T2I-JiT-H/     # 512×512 text-to-image decoder, config.json + model.safetensors, fp32, 4.0 GB
```

The text-to-image pair has its own codebooks (stored in PixeLLM-T2I-JiT-H). Codes of PixeLLM-T2I-AR must be decoded
with PixeLLM-T2I-JiT-H, and codes of PixeLLM-AR with PixeLLM-JiT-H.

### PixeLLM-AR

- **Architecture**: Qwen3.5 causal LM (`Qwen3_5ForConditionalGeneration` in transformers).
  - 32 layers (24 gated-delta linear-attention layers and 8 full-attention layers), hidden size 2560.
  - 4.37 B parameters in the language model.
  - The checkpoint also contains the Qwen3.5 vision tower (0.33 B parameters). Its only purpose is to let the
    standard class load the checkpoint; PixeLLM never uses it.
- **Vocabulary**: 313,856 tokens. The text vocabulary is followed by 4 × 16,384 image-code tokens `<ll_i>`, `<lh_i>`,
  `<hl_i>`, `<hh_i>`, starting at id 248320.
- **Prompt**: `<|im_start|>user\n{ImageNet class name}<|im_end|>\n<|im_start|>assistant\n`. The class names are
  listed in `assets/imagenet_class_names.json`.
- **Output**: 256 code tokens in the order LL₀ LH₀ HL₀ HH₀ LL₁ …, i.e. the 4 bands of each 8×8 raster position in
  turn. At each step, sampling is restricted to the codes of that step's band (`pixellm/ar.py`).

### PixeLLM-JiT-H

- **Architecture**: JiT-H/16 (depth 32, hidden size 1280, 16 heads, patch 16), 1.01 B parameters including the 4
  codebooks (16,384 × 768 each).
- **Conditioning**:
  - The codes are looked up in the codebooks and inverse-Haar transformed into 256 context tokens. These tokens are
    appended to the noisy image tokens.
  - The class label enters through adaLN and 32 in-context tokens. Label 1001 is the null label used by
    classifier-free guidance (CFG).
- **Sampler**: flow ODE from noise (t = 0) to the image (t = 1) with Heun's method, 50 steps. Class CFG with scale 3
  is applied for t ∈ (0.1, 1].
- **Format**: `config.json` holds the architecture and the default sampler settings; `model.safetensors` holds the
  weights.

### PixeLLM-T2I-AR

- **Architecture, vocabulary and output**: the same as PixeLLM-AR (Qwen3.5, 4.37 B parameters in the language model,
  4 × 16,384 image-code tokens, 256 codes per image in the order LL₀ LH₀ HL₀ HH₀ LL₁ …).
- **Prompt**: `<|im_start|>user\n{text prompt}<|im_end|>\n<|im_start|>assistant\n` with a free-text prompt. The empty
  prompt is the unconditional input of classifier-free guidance.
- **Sampling**: at each step, guidance against the empty prompt (scale 7 for the reported numbers), temperature 1, no
  truncation, restricted to the codes of that step's band (`pixellm/ar.py`).

### PixeLLM-T2I-JiT-H

- **Architecture**: JiT-H/32 at 512×512 (depth 32, hidden size 1280, 16 heads, patch 32), 1.01 B parameters including
  its 4 codebooks (16,384 × 768 each). The 16 × 16 grid of image tokens is the grid of the 256 context tokens.
- **Conditioning**: the codes only, as context tokens (no class input). A learned null context replaces the codes in
  the unconditional branch.
- **Sampler**: flow ODE with Heun's method, 50 steps. CFG on the codes with scale 5 is applied for t ∈ (0.1, 1]
  (`config.json`).

SHA-256 checksums of all weight files are in `weights/SHA256SUMS`.

## Installation

The reported numbers were produced with PyTorch 2.11.0 and transformers 5.14.1 on NVIDIA B300 GPUs.

```bash
pip install -r requirements.txt
```

`torch-fidelity` is the JiT version (github.com/LTH14/torch-fidelity), the same one the JiT FID numbers use. Two files
are needed for gFID:
- **Inception weights**: `weights-inception-2015-12-05-6726825d.pth`, MD5 `1eec4b24ebfe94f414fe318734220606`.
  torch-fidelity downloads it on first use; pass `--inception <path>` to use a local copy instead.
- **Reference statistics**: `assets/jit_in256_stats.npz`, from the JiT repository.

## Quick start

Generate 4 images for each of 8 classes on a single GPU:

```bash
python scripts/demo.py --ar weights/PixeLLM-AR --decoder weights/PixeLLM-JiT-H \
    --classes 207,360,387,974,88,979,417,279 --per_class 4 --out demo
```

The output is `demo/grid.png` plus one PNG per image. The two models can also be used from Python:

```python
import torch
from pixellm.ar import load_ar, build_prompts, sample_codes
from pixellm.jit_h import load_decoder

model, tokenizer = load_ar('weights/PixeLLM-AR')
prompts, empty, pad_id = build_prompts(tokenizer)
labels = [207, 207, 360, 360]
codes = sample_codes(model, prompts, empty, pad_id, labels, seed=0, min_p=0.02)   # (4, 4, 64)

decoder = load_decoder('weights/PixeLLM-JiT-H')                                    # cfg 3, Heun 50 steps
images = decoder.decode(codes, torch.tensor(labels, device='cuda'))               # (4, 3, 256, 256) in [-1, 1]
```

## gFID protocol

`scripts/run_gfid.sh` runs the protocol on one node with 8 GPUs (set `NPROC` to change the GPU count) and writes
everything under `runs/gfid/`:

```bash
bash scripts/run_gfid.sh runs/gfid
cat runs/gfid/decode/summary.json        # {"gfid": ..., ...}
```

1. `scripts/sample_codes.py`: PixeLLM-AR samples the codes of every class (T 1, min-p 0.02, seed 1).
2. `scripts/select_codes.py`: 50 code sequences are kept per class.
3. `scripts/decode_fid.py`: PixeLLM-JiT-H decodes them (Heun 50 steps, CFG 3 on t ∈ (0.1, 1], noise seed 1), and the
   gFID-50K is computed from the Inception-v3 features of torch-fidelity against `assets/jit_in256_stats.npz`.

The settings of every step are the defaults of `scripts/run_gfid.sh`. On 8× NVIDIA B300 the run takes about 45 min.

### Reproducibility

- **Seeds**: every random number is seeded. The AR seed of a batch depends on the rank, so the samples depend on the
  number of processes and the batch size. 1.589 was obtained with 8 processes and batch 250 on 8× NVIDIA B300.
- **Other GPU models**: the seeded CUDA sampling draws a different random stream, so the individual samples differ
  and the last digits of the gFID can change.
- **Linear-attention layers**: these use the PyTorch gated-delta implementation of transformers. `load_ar` disables
  the optional `flash-linear-attention` / `causal-conv1d` kernels so that the computation is the same on every
  installation.

## GenEval2

[GenEval2](https://github.com/facebookresearch/GenEval2) has 800 prompts and 6,012 VQA questions in total. Soft-TIFA
asks a VQA judge (Qwen3-VL-8B-Instruct) every question of a prompt and keeps the probability of the correct answer.
The AM averages these probabilities within a prompt; the GM takes their geometric mean, so a prompt scores high only
if all of its questions are answered correctly. Both are averaged over the 800 prompts.

PixeLLM-T2I-AR + PixeLLM-T2I-JiT-H, one image per prompt (all scores: higher is better):

| Soft-TIFA AM | Soft-TIFA GM | Object | Attribute | Count | Position | Verb |
|---|---|---|---|---|---|---|
| **74.55** | **32.19** | 91.54 | 75.90 | 56.20 | 73.96 | 43.95 |

Object … Verb are the per-skill AM of the official `soft_tifa_analysis.py`. Its per-atomicity GM (prompts with 3 to 10
atoms, 100 prompts each) is 47.38, 46.54, 36.23, 36.66, 27.15, 25.26, 21.86, 16.42.

`scripts/run_geneval2.sh` runs both steps below on one node with 8 GPUs (set `NPROC` to change the GPU count). It
clones the official repository at commit `a6e82d2` into `GenEval2/` if `GENEVAL2` does not point to a clone:

```bash
SCORE_PYTHON=/path/to/geneval2-env/bin/python bash scripts/run_geneval2.sh runs/geneval2
cat runs/geneval2/score/summary.json     # {"soft_tifa_am": ..., "soft_tifa_gm": ..., "per_skill_am": ...}
```

**Step 1: images** with `scripts/geneval2_generate.py` (PixeLLM environment).
- One image per benchmark prompt, 512×512. Prompt i is handled by process i mod 8.
- AR: guidance scale 7 against the empty prompt, temperature 1, no truncation. Batches of 50 prompts per process,
  seed `10^8 · seed + 10^5 · rank + batch index` with seed 0.
- Decoder: Heun 50 steps, guidance scale 5 on the codes for t ∈ (0.1, 1], bf16 autocast with fp32 weights, TF32 off.
  Image i starts from the noise of a CPU generator seeded with `10^8 · noise_seed + 10^6 + i`, noise seed 1.
- Output: `images/NNNN.png`, `codes.npy` (`[800, 4, 64]`) and `image_filepath_data.json` (`{prompt: image path}`, the
  input format of the official evaluation).

```bash
torchrun --standalone --nproc_per_node 8 scripts/geneval2_generate.py --ar weights/PixeLLM-T2I-AR \
    --decoder weights/PixeLLM-T2I-JiT-H --benchmark GenEval2/geneval2_data.jsonl --out runs/geneval2
```

**Step 2: Soft-TIFA** with `scripts/geneval2_score.py` (scoring environment).
- The official `evaluation.py` and `soft_tifa_analysis.py` are imported unchanged. The script only splits the prompts
  over the GPUs (one process per GPU) and merges the results in benchmark order. The totals are computed as in the
  official `evaluation.py`, so they equal a single-process official run.
- Scoring environment, as required by GenEval2: `pip install torch transformers==4.57.0 accelerate pillow tqdm scipy`.
  The reported numbers used torch 2.11.0, transformers 4.57.0 and Qwen3-VL-8B-Instruct revision `0c351dd`.

**Notes.**
- The two guidance scales (AR 7, decoder 5) were chosen on GenEval2.
- The reported numbers were produced with 8 processes on 8× NVIDIA RTX PRO 6000 Blackwell. As for gFID, the AR samples
  depend on the number of processes and on the GPU model, so other setups give different images and slightly
  different scores.
- Run time on 8× NVIDIA RTX PRO 6000 Blackwell: about 2 min for the images and 4 min for the scoring.
- The GenEval2 code and data (CC BY-NC 4.0) are not part of this repository.

## Repository layout

```
pixellm/ar.py          PixeLLM-AR loading, prompts, band-restricted min-p sampling
pixellm/jit_h.py       JiT-H decoder (256 class-conditional; 512 with or without class), codes -> context, Heun sampler with interval CFG
pixellm/model_util.py  RMSNorm / 2D RoPE (from JiT)
pixellm/selection.py   50-per-class selection of step 2
pixellm/fid.py         Inception features and FID (torch-fidelity)
pixellm/dist.py        torchrun setup, fixed per-image noise
scripts/               demo.py, sample_codes.py, select_codes.py, decode_fid.py, run_gfid.sh, t2i.py (text-to-image),
                       geneval2_generate.py, geneval2_score.py, run_geneval2.sh (GenEval2)
assets/                ImageNet class names, JiT ImageNet-256 reference statistics, README figures
train/                 training code: codebooks, both models, 512 decoder, text-to-image (see train/README.md)
```

## Training

`train/` contains the training code: codebooks, a class-conditional AR model and 256 / 512 decoders on ImageNet-1k, and
text-to-image models from (image, prompt) pairs. [`train/README.md`](train/README.md) gives the launch commands.

## Text-to-image

`scripts/t2i.py` generates 512×512 images from text prompts with a text-conditional AR model (guidance against the
empty prompt, default scale 7) and a 512 decoder without class input (guidance on the codes, scale from its
`config.json`). Use the released PixeLLM-T2I-AR + PixeLLM-T2I-JiT-H, or two models trained by `train/t2i/`:

```bash
python scripts/t2i.py --ar weights/PixeLLM-T2I-AR --decoder weights/PixeLLM-T2I-JiT-H \
    --prompt "a photo of two red apples on a wooden table" --out t2i_out
torchrun --nproc_per_node 8 scripts/t2i.py --ar ... --decoder ... --prompts prompts.txt --out t2i_out
```

PixeLLM-T2I gives its best results on object-centric prompts (objects with counts, colors and spatial relations, as
in the GenEval2 prompts above). For other prompts, such as complex scenes, the quality is often much lower.

## Acknowledgements

- The decoder network and the reference statistics come from [JiT](https://github.com/LTH14/JiT) (Li & He, *Back to
  Basics: Let Denoising Generative Models Denoise*, 2025).
- PixeLLM-AR uses the Qwen3.5 architecture and tokenizer.
- gFID is computed with [torch-fidelity](https://github.com/toshas/torch-fidelity) (JiT version).
- GenEval2 scores use the official [GenEval2](https://github.com/facebookresearch/GenEval2) evaluation with
  Qwen3-VL-8B-Instruct as the judge.

See `NOTICE` for the licenses.

## Citation

```bibtex
@inproceedings{zhang2026pixellm,
  title={Pixel-space Autoregressive Image Synthesis via Spectrum Serialization and Flow-based Refinement},
  author={Zhang, Guiwei and Zhang, Tianyu and Bai, Yalong and Ba, Ying and Tan, Zichang and Yang, Yang},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}

@article{li2025jit,
  title={Back to Basics: Let Denoising Generative Models Denoise},
  author={Li, Tianhong and He, Kaiming},
  journal={arXiv preprint arXiv:2511.13720},
  year={2025}
}
```
