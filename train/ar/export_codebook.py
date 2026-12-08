# The 4 frozen codebooks of PixeLLM-JiT-H (bands LL, LH, HL, HH; 16384 x 768 each, fp32) -> one safetensors file for
# encode_codes.py. These are the codebooks that define the 256 image codes of PixeLLM-AR.
#   python train/ar/export_codebook.py --decoder weights/PixeLLM-JiT-H --out /data/codes/codebooks.safetensors
import argparse
import hashlib
import os

import torch
from safetensors.torch import load_file, save_file

BANDS = ('LL', 'LH', 'HL', 'HH')
# SHA-256 of the 4 codebooks (fp32 bytes, band order LL, LH, HL, HH)
CODEBOOK_SHA256 = '7567ffad90ca3f860744e5aa640b70475747c33639dd8052ad7e8fd77218dc18'


def codebook_sha256(books):
    return hashlib.sha256(b''.join(b.float().contiguous().numpy().tobytes() for b in books)).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoder', required=True, help='PixeLLM-JiT-H weight directory')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sd = load_file(os.path.join(args.decoder, 'model.safetensors'))
    books = [sd[f'vq.{b}.embed'].float().contiguous() for b in range(len(BANDS))]
    assert all(b.shape == (16384, 768) for b in books), [tuple(b.shape) for b in books]
    sha = codebook_sha256(books)
    assert sha == CODEBOOK_SHA256, f'unexpected codebooks: sha256 {sha}'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(dict(zip(BANDS, books)), args.out, metadata={'sha256': sha})
    print(f'{args.out}: 4 x {tuple(books[0].shape)} codebooks, sha256 {sha}')


if __name__ == '__main__':
    main()
