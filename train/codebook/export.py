"""Codebook checkpoint (train/codebook/train.py) -> one safetensors file with the 4 codebooks (keys LL, LH, HL, HH;
16384 x 768 fp32 each). The file is the --codebooks input of train/ar/encode_codes.py and of
train/jit_h/init_from_official.py (CODEBOOKS=... in train/ar/run.sh and train/jit_h/run.sh).
  python train/codebook/export.py --ckpt runs/codebook/checkpoint-last.pth --out runs/codebook/codebooks.safetensors"""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

BANDS = ('LL', 'LH', 'HL', 'HH')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    ck = torch.load(args.ckpt, map_location='cpu')
    books = [ck['codebooks'][b]['embed'].float().contiguous() for b in BANDS]
    assert all(torch.isfinite(b).all() for b in books)
    sha = hashlib.sha256(b''.join(b.numpy().tobytes() for b in books)).hexdigest()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(dict(zip(BANDS, books)), args.out, metadata={'sha256': sha, 'epoch': str(ck['epoch'] + 1)})
    print(f'{args.out}: 4 x {tuple(books[0].shape)} codebooks after {ck["epoch"] + 1} epochs, sha256 {sha}')


if __name__ == '__main__':
    main()
