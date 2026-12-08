"""Step 1 of the gFID protocol: sample code sequences with PixeLLM-AR (default: 200 per class, T 1, min-p 0.02).
  torchrun --nproc_per_node 8 scripts/sample_codes.py --ar weights/PixeLLM-AR --out runs/gfid
Rows are class-major (row = class * per_class + j). Rank r samples rows r, r + world, ... in batches of --batch; batch b
of rank r uses the seed  seed * 10^8 + r * 10^5 + b. The reported numbers used 8 ranks, --batch 250, --seed 1.
Writes <out>/samples.npy (uint16, [1000 * per_class, 4, 64]) and <out>/samples.json."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from pixellm.ar import build_prompts, load_ar, sample_codes  # noqa: E402
from pixellm.dist import save_array, setup_distributed  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ar', required=True, help='PixeLLM-AR weights directory')
    p.add_argument('--out', required=True)
    p.add_argument('--per_class', type=int, default=200)
    p.add_argument('--min_p', type=float, default=0.02)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--cfg', type=float, default=1.0, help='guidance scale against the empty prompt (1 = none)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--batch', type=int, default=250)
    args = p.parse_args()
    rank, world = setup_distributed()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_ar(args.ar)
    prompts, empty, pad_id = build_prompts(tokenizer)
    labels = np.repeat(np.arange(1000), args.per_class)
    mine = np.arange(len(labels))[rank::world]
    t0, pieces = time.time(), []
    with torch.inference_mode():
        for number, start in enumerate(range(0, len(mine), args.batch)):
            rows = mine[start:start + args.batch]
            seed = args.seed * 100000000 + rank * 100000 + number
            codes = sample_codes(model, prompts, empty, pad_id, labels[rows].tolist(), seed, cfg=args.cfg,
                                 temperature=args.temperature, min_p=args.min_p)
            pieces.append(codes.cpu().numpy())
            if rank == 0 and number % 5 == 0:
                print(f'batch {number}: {start + len(rows)}/{len(mine)} rows, {time.time() - t0:.0f}s', flush=True)
    save_array(out / f'samples-rank{rank}.npy', np.concatenate(pieces).astype(np.uint16))
    dist.barrier()
    if rank == 0:
        samples = np.zeros((len(labels), 4, 64), np.uint16)
        for r in range(world):
            samples[np.arange(len(labels))[r::world]] = np.load(out / f'samples-rank{r}.npy')
        save_array(out / 'samples.npy', samples)
        (out / 'samples.json').write_text(json.dumps({**vars(args), 'world_size': world, 'rows': len(labels),
                                                       'seconds': time.time() - t0}, indent=2) + '\n')
        for r in range(world):
            (out / f'samples-rank{r}.npy').unlink()
        print('samples:', out / 'samples.npy', samples.shape, flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
