"""Quality of a set of codebooks on ImageNet images: per band usage share, perplexity / K and relative quantization
error ||x - q||^2 / ||x||^2 of the band vectors (no flips). Accepts a codebook file of export.py (keys LL, LH, HL,
HH) or a PixeLLM-JiT-H model.safetensors (keys vq.{0..3}.embed).
  python train/codebook/evaluate.py --codebooks runs/codebook/codebooks.safetensors --data_path data/imagenet256 --split val
  python train/codebook/evaluate.py --codebooks weights/PixeLLM-JiT-H/model.safetensors --data_path data/imagenet256 --split val"""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vq import BANDS, band_vectors  # noqa: E402


def load_codebooks(path):
    with safe_open(path, 'pt') as f:
        keys = set(f.keys())
        names = BANDS if set(BANDS) <= keys else [f'vq.{b}.embed' for b in range(4)]
        return [f.get_tensor(k).float() for k in names]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--codebooks', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--split', default='val')
    p.add_argument('--max_images', default=50000, type=int)
    p.add_argument('--batch_size', default=256, type=int)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    books = [b.cuda() for b in load_codebooks(args.codebooks)]
    size = books[0].shape[0]
    files = sorted(f for f in glob.glob(os.path.join(args.data_path, f'{args.split}256', '*.npy'))
                   if not f.endswith('_labels.npy'))
    assert files, f'no shards in {args.data_path}/{args.split}256'
    counts = [torch.zeros(size, dtype=torch.float64, device='cuda') for _ in BANDS]
    err = [0.0] * 4
    energy = [0.0] * 4
    seen = 0
    for f in files:
        imgs = np.load(f, mmap_mode='r')
        for i in range(0, len(imgs), args.batch_size):
            if seen >= args.max_images:
                break
            x = torch.from_numpy(np.array(imgs[i:i + args.batch_size][:args.max_images - seen]))
            x = x.permute(0, 3, 1, 2).cuda()
            seen += len(x)
            for b, (flat, book) in enumerate(zip(band_vectors(x), books)):
                e2 = book.pow(2).sum(-1)
                ind = torch.cat([torch.addmm(e2.unsqueeze(0), c, book.t(), beta=1.0, alpha=-2.0).argmin(-1)
                                 for c in flat.split(8192)])
                counts[b] += torch.bincount(ind, minlength=size).double()
                err[b] += (flat - book[ind]).pow(2).sum(dtype=torch.float64).item()
                energy[b] += flat.pow(2).sum(dtype=torch.float64).item()
    res = {'codebooks': args.codebooks, 'split': args.split, 'images': seen}
    for b, name in enumerate(BANDS):
        prob = counts[b] / counts[b].sum()
        nz = prob[prob > 0]
        res[name] = {'usage': round((counts[b] > 0).double().mean().item(), 5),
                     'perplexity_over_k': round(torch.exp(-(nz * nz.log()).sum()).item() / size, 5),
                     'rel_error': round(err[b] / energy[b], 5)}
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
