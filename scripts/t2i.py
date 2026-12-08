"""Text-to-image with a text-to-image PixeLLM-AR (train/t2i/) and a 512x512 decoder without class conditioning
(train/jit_h512/, --mode t2i): the AR model writes the 256 codes of each prompt (guidance against the empty prompt),
the decoder renders them at 512x512 with guidance on the codes (learned null context).
  python scripts/t2i.py --ar runs/t2i/ar/hf-<step> --decoder runs/t2i/jit_h512/export \
      --prompt "a photo of two red apples on a wooden table" --out t2i_out
  torchrun --nproc_per_node 8 scripts/t2i.py --ar ... --decoder ... --prompts prompts.txt --out t2i_out
--prompts: a .txt file (one prompt per line) or a .jsonl file ({"prompt": ...} per line). Prompt i is handled by rank
i % world; its AR batch seed is seed * 10^8 + rank * 10^5 + batch index and its decoder noise seed
noise_seed * 10^8 + 10^6 + i. Writes <out>/<i>.png (5 digits) and <out>/images.json ([{"index", "prompt", "image"}])."""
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
from pixellm.dist import fixed_noise, setup_distributed  # noqa: E402
from pixellm.fid import to_uint8  # noqa: E402
from pixellm.jit_h import load_decoder  # noqa: E402


def read_prompts(args):
    texts = list(args.prompt or [])
    if args.prompts:
        path = Path(args.prompts)
        lines = [l.rstrip('\n') for l in path.read_text().splitlines() if l.strip()]
        texts += [json.loads(l)['prompt'] for l in lines] if path.suffix == '.jsonl' else lines
    assert texts, 'give --prompt and/or --prompts'
    return texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ar', required=True, help='text-to-image PixeLLM-AR (Hugging Face format)')
    p.add_argument('--decoder', required=True, help='512 decoder without class conditioning (config.json + model.safetensors)')
    p.add_argument('--prompt', action='append', help='a prompt (repeatable)')
    p.add_argument('--prompts', help='.txt (one per line) or .jsonl ({"prompt": ...})')
    p.add_argument('--out', required=True)
    p.add_argument('--ar_cfg', type=float, default=7.0, help='AR guidance scale against the empty prompt (1 = none)')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--min_p', type=float, default=0.0, help='AR min-p truncation (0 = plain sampling)')
    p.add_argument('--dec_cfg', type=float, default=None, help='decoder guidance on the codes [config.json: 3]')
    p.add_argument('--steps', type=int, default=None, help='decoder sampling steps [config.json: 50]')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--noise_seed', type=int, default=1)
    p.add_argument('--ar_batch', type=int, default=50)
    p.add_argument('--batch', type=int, default=25)
    args = p.parse_args()
    rank, world = setup_distributed()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = read_prompts(args)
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
                                          temperature=args.temperature, min_p=args.min_p))
        del model
        torch.cuda.empty_cache()
    ar_seconds = time.time() - t0
    decoder = load_decoder(args.decoder, cfg=args.dec_cfg, steps=args.steps)
    assert not decoder.net.class_cond, 'scripts/t2i.py needs a decoder without class conditioning'
    codes = torch.cat(codes) if codes else torch.zeros(0, 4, 64, dtype=torch.long, device='cuda')
    for start in range(0, len(mine), args.batch):
        rows = mine[start:start + args.batch]
        images = decoder.decode(codes[start:start + args.batch], None,
                                fixed_noise(rows, args.noise_seed, size=decoder.img_size))
        for i, im in zip(rows, to_uint8(images).permute(0, 2, 3, 1).cpu().numpy()):
            Image.fromarray(im).save(out / f'{i:05d}.png')
    dist.barrier()
    if rank == 0:
        index = [{'index': i, 'prompt': t, 'image': f'{i:05d}.png'} for i, t in enumerate(texts)]
        (out / 'images.json').write_text(json.dumps(index, indent=1, ensure_ascii=False) + '\n')
        print(f'{len(texts)} images in {out} (AR {ar_seconds:.0f} s, total {time.time() - t0:.0f} s)', flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
