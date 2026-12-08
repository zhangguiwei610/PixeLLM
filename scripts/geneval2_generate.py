"""GenEval2 images: one 512x512 image per benchmark prompt (800 prompts) with PixeLLM-T2I-AR + PixeLLM-T2I-JiT-H.

The prompts are read from the benchmark file of the official GenEval2 repository (geneval2_data.jsonl). Prompt i is
handled by rank i % world:
  - AR: guidance scale --ar_cfg against the empty prompt, temperature 1, no truncation; batches of --ar_batch prompts,
    batch seed seed * 10^8 + rank * 10^5 + batch index;
  - decoder: guidance on the codes (scale from config.json unless --dec_cfg), Heun 50 steps, initial noise seeded with
    noise_seed * 10^8 + 10^6 + i.
Writes <out>/images/NNNN.png, <out>/codes.npy ([800, 4, 64] uint16) and <out>/image_filepath_data.json
({prompt: absolute image path}, the input format of the official evaluation).

  torchrun --standalone --nproc_per_node 8 scripts/geneval2_generate.py --ar weights/PixeLLM-T2I-AR \
      --decoder weights/PixeLLM-T2I-JiT-H --benchmark GenEval2/geneval2_data.jsonl --out runs/geneval2
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from pixellm.ar import build_text_prompts, load_ar, sample_codes  # noqa: E402
from pixellm.dist import fixed_noise, save_array, setup_distributed  # noqa: E402
from pixellm.fid import to_uint8  # noqa: E402
from pixellm.jit_h import load_decoder  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ar', required=True, help='PixeLLM-T2I-AR (Hugging Face format)')
    p.add_argument('--decoder', required=True, help='PixeLLM-T2I-JiT-H (config.json + model.safetensors)')
    p.add_argument('--benchmark', required=True, help='geneval2_data.jsonl of the official GenEval2 repository')
    p.add_argument('--out', required=True)
    p.add_argument('--ar_cfg', type=float, default=7.0, help='AR guidance scale against the empty prompt')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--dec_cfg', type=float, default=None, help='decoder guidance on the codes [config.json: 5]')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--noise_seed', type=int, default=1)
    p.add_argument('--ar_batch', type=int, default=50)
    p.add_argument('--batch', type=int, default=25)
    args = p.parse_args()
    rank, world = setup_distributed()
    out = Path(args.out).resolve()
    (out / 'images').mkdir(parents=True, exist_ok=True)
    texts = [json.loads(line)['prompt'] for line in open(args.benchmark) if line.strip()]
    mine = np.arange(len(texts))[rank::world]
    t0 = time.time()
    codes = []
    if len(mine):
        model, tokenizer = load_ar(args.ar)
        prompts, empty, pad_id = build_text_prompts(tokenizer, [texts[i] for i in mine])
        with torch.inference_mode():
            for number, start in enumerate(range(0, len(mine), args.ar_batch)):
                seed = args.seed * 100000000 + rank * 100000 + number
                batch = prompts[start:start + args.ar_batch]
                codes.append(sample_codes(model, batch, empty, pad_id, list(range(len(batch))), seed, cfg=args.ar_cfg,
                                          temperature=args.temperature, min_p=0.0))
        del model
        torch.cuda.empty_cache()
    ar_seconds = time.time() - t0
    codes = torch.cat(codes) if codes else torch.zeros(0, 4, 64, dtype=torch.long, device='cuda')
    save_array(out / f'codes-rank{rank}.npy', codes.cpu().numpy().astype(np.uint16))
    decoder = load_decoder(args.decoder, cfg=args.dec_cfg)
    assert not decoder.net.class_cond, 'needs the text-to-image decoder (no class conditioning)'
    for start in range(0, len(mine), args.batch):
        rows = mine[start:start + args.batch]
        images = decoder.decode(codes[start:start + args.batch], None,
                                fixed_noise(rows, args.noise_seed, size=decoder.img_size))
        for i, im in zip(rows, to_uint8(images).permute(0, 2, 3, 1).cpu().numpy()):
            Image.fromarray(im).save(out / 'images' / f'{i:04d}.png')
    dist.barrier()
    if rank == 0:
        full = np.zeros((len(texts), 4, 64), np.uint16)
        for r in range(world):
            full[r::world] = np.load(out / f'codes-rank{r}.npy')
            (out / f'codes-rank{r}.npy').unlink()
        save_array(out / 'codes.npy', full)
        index = {t: str(out / 'images' / f'{i:04d}.png') for i, t in enumerate(texts)}
        assert len(index) == len(texts), 'duplicate prompts in the benchmark file'
        (out / 'image_filepath_data.json').write_text(json.dumps(index, indent=1, ensure_ascii=False) + '\n')
        print(f'{len(texts)} images in {out} (AR {ar_seconds:.0f} s, total {time.time() - t0:.0f} s)', flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
