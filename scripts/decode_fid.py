"""Step 3 of the gFID protocol: decode the selected codes with PixeLLM-JiT-H (Heun 50 steps, class CFG 3 inside
t in (0.1, 1], fixed per-image noise) and compute FID-50K against assets/jit_in256_stats.npz.
  torchrun --nproc_per_node 8 scripts/decode_fid.py --decoder weights/PixeLLM-JiT-H --codes runs/gfid/selected.npy \
      --out runs/gfid/decode [--save_images]
Row r (class r // per_class) is decoded by rank r % world in batches of --batch with noise seed
noise_seed * 10^8 + 10^6 + r. The reported numbers used 8 ranks, --batch 250, --noise_seed 1.
Writes <out>/summary.json (+ <out>/images/<row>_<class>.png with --save_images)."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from pixellm.dist import fixed_noise, save_array, setup_distributed  # noqa: E402
from pixellm.fid import REF_STATS, feature_extractor, fid, to_uint8  # noqa: E402
from pixellm.jit_h import load_decoder  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--decoder', required=True, help='PixeLLM-JiT-H weights directory')
    p.add_argument('--codes', required=True, help='[1000 * n, 4, 64] class-major codes (scripts/select_codes.py)')
    p.add_argument('--out', required=True)
    p.add_argument('--cfg', type=float, default=3.0)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--noise_seed', type=int, default=1)
    p.add_argument('--batch', type=int, default=250)
    p.add_argument('--ref', default=str(REF_STATS))
    p.add_argument('--inception', default=None, help='local weights-inception-2015-12-05-6726825d.pth (default: download)')
    p.add_argument('--save_images', action='store_true')
    args = p.parse_args()
    rank, world = setup_distributed()
    out = Path(args.out)
    (out / 'images' if args.save_images else out).mkdir(parents=True, exist_ok=True)
    codes_all = np.load(args.codes, mmap_mode='r')
    assert codes_all.shape[1:] == (4, 64) and len(codes_all) % 1000 == 0 and int(codes_all.max()) < 16384
    per_class = len(codes_all) // 1000
    labels_all = np.arange(len(codes_all)) // per_class
    mine = np.arange(len(codes_all))[rank::world]
    if rank == 0:
        feature_extractor(args.inception)  # download once before the other ranks load it
    dist.barrier()
    extractor = feature_extractor(args.inception)
    decoder = load_decoder(args.decoder, cfg=args.cfg, steps=args.steps)
    t0, feats = time.time(), []
    for start in range(0, len(mine), args.batch):
        rows = mine[start:start + args.batch]
        codes = torch.from_numpy(np.asarray(codes_all[rows]).astype(np.int64)).cuda()
        labels = torch.from_numpy(labels_all[rows]).cuda()
        images = decoder.decode(codes, labels, fixed_noise(rows, args.noise_seed))
        assert torch.isfinite(images).all()
        images = to_uint8(images)
        feats.append(extractor(images)[0].cpu().numpy())
        if args.save_images:
            from PIL import Image
            for r, y, im in zip(rows, labels_all[rows], images.permute(0, 2, 3, 1).cpu().numpy()):
                Image.fromarray(im).save(out / 'images' / f'{r:05d}_{y:03d}.png')
        if rank == 0:
            print(f'{start + len(rows)}/{len(mine)} images per rank, {time.time() - t0:.0f}s', flush=True)
    save_array(out / f'features-rank{rank}.npy', np.concatenate(feats))
    dist.barrier()
    if rank == 0:
        full = np.empty((len(codes_all), 2048), np.float32)
        for r in range(world):
            full[r::world] = np.load(out / f'features-rank{r}.npy')
        torch.set_num_threads(32)
        value, stats = fid(full, args.ref)
        np.savez(out / 'inception_statistics.npz', **stats)
        summary = {'gfid': value, 'num_images': len(codes_all), 'codes': args.codes, 'cfg': args.cfg, 'steps': args.steps,
                   'noise_seed': args.noise_seed, 'world_size': world, 'batch': args.batch, 'seconds': time.time() - t0}
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        for r in range(world):
            (out / f'features-rank{r}.npy').unlink()
        print(f'gFID-{len(codes_all) // 1000}K {value:.3f}', json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
