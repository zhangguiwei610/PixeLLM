# ImageNet shards (train/data/prepare_imagenet.py) -> the 256 discrete codes of every image, in the code format of
# PixeLLM: uint16 [N, 4, 64] = bands LL, LH, HL, HH x raster positions of the 8x8 band grid.
# An image in [-1, 1] is split into 16 x 16 patches (768-d, (c, i, j) order); a one-level Haar transform over the 16 x 16
# patch grid gives 4 bands of 8 x 8 tokens, and every token is replaced by the index of its nearest code (L2, FP32, no
# TF32) in the frozen codebook of its band (export_codebook.py).
# --tencrop (training set): 10 fixed views per image, <name>_tc{0..9}.npy: view 2c + f, crop c = the image itself (c = 0)
# or a corner crop (top-left, top-right, bottom-left, bottom-right) of the image bicubically upscaled by 1.1, f = flip.
# Without it (validation set): the image itself, <name>.npy. Labels go to <name>_labels.npy (int32). Shards are split
# over the ranks; finished shards are skipped on restart.
#   torchrun --nproc_per_node 8 train/ar/encode_codes.py --codebooks codebooks.safetensors --data /data/imagenet256 \
#       --split train --tencrop --out /data/codes
#   torchrun --nproc_per_node 8 train/ar/encode_codes.py --codebooks codebooks.safetensors --data /data/imagenet256 \
#       --split val --out /data/codes
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

BANDS = ('LL', 'LH', 'HL', 'HH')
PATCH_SIZE = 16


def haar_dwt2d(x):
    """one-level orthonormal 2D Haar transform over the token grid, fp32: (N, H*W, D) row-major tokens
    -> 4 bands (LL, LH, HL, HH), each (N, H*W/4, D)"""
    n, t, d = x.shape
    h = w = int(t ** 0.5)
    x = x.float().reshape(n, h, w, d)
    a, b = x[:, 0::2, 0::2], x[:, 0::2, 1::2]
    c, e = x[:, 1::2, 0::2], x[:, 1::2, 1::2]
    ll = (a + b + c + e) * 0.5
    lh = (a - b + c - e) * 0.5
    hl = (a + b - c - e) * 0.5
    hh = (a - b - c + e) * 0.5
    return [band.reshape(n, -1, d) for band in (ll, lh, hl, hh)]


@torch.no_grad()
def encode(x, books, chunk=8192):
    """x: uint8 [B, 3, H, W] on GPU -> int64 codes [B, 4, H*W/1024]"""
    img = x.float().div_(255) * 2 - 1
    tokens = F.unfold(img, PATCH_SIZE, stride=PATCH_SIZE).transpose(1, 2)
    out = []
    for band, embed in zip(haar_dwt2d(tokens), books):
        flat = band.reshape(-1, band.shape[-1])
        e2 = embed.pow(2).sum(-1)
        ind = torch.cat([torch.addmm(e2.unsqueeze(0), c, embed.t(), beta=1.0, alpha=-2.0).argmin(-1)
                         for c in flat.split(chunk)])
        out.append(ind.view(band.shape[0], -1))
    return torch.stack(out, 1)


def tencrop_views(scale=1.1):
    """the 10 views of --tencrop as functions of a uint8 [B, 3, H, W] batch"""
    def crop(c):
        def fn(x):
            if c == 0:
                return x
            h, w = x.shape[-2:]
            H, W = round(h * scale), round(w * scale)
            up = F.interpolate(x.float(), size=(H, W), mode='bicubic', align_corners=False).round_().clamp_(0, 255)
            top, left = (0 if c in (1, 2) else H - h), (0 if c in (1, 3) else W - w)
            return up[..., top:top + h, left:left + w].to(torch.uint8)
        return fn
    views = {}
    for c in range(5):
        views[f'_tc{2 * c}'] = crop(c)
        views[f'_tc{2 * c + 1}'] = lambda b, fn=crop(c): fn(b).flip(-1)
    return views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codebooks', required=True, help='output of export_codebook.py')
    ap.add_argument('--data', required=True, help='root of the <split>256 image shards')
    ap.add_argument('--split', default='train')
    ap.add_argument('--tencrop', action='store_true', help='the 10 training views instead of the image itself')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch_size', type=int, default=512)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    sd = load_file(args.codebooks)
    books = [sd[b].float().cuda() for b in BANDS]
    src = os.path.join(args.data, f'{args.split}256')
    dst = os.path.join(args.out, args.split)
    os.makedirs(dst, exist_ok=True)
    views = tencrop_views() if args.tencrop else {'': lambda b: b}
    names = sorted(f[:-4] for f in os.listdir(src) if f.endswith('.npy') and not f.endswith('_labels.npy'))
    for si, name in enumerate(names):
        if si % world != rank or os.path.exists(os.path.join(dst, name + '_labels.npy')):  # labels are written last
            continue
        imgs = np.load(os.path.join(src, name + '.npy'), mmap_mode='r')
        res = {k: [] for k in views}
        for i in range(0, len(imgs), args.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + args.batch_size])).cuda().permute(0, 3, 1, 2)
            for k, fn in views.items():
                res[k].append(encode(fn(x), books).cpu().numpy().astype(np.uint16))
        for k, v in res.items():
            np.save(os.path.join(dst, f'{name}{k}.npy'), np.concatenate(v))
        np.save(os.path.join(dst, name + '_labels.npy'),
                np.load(os.path.join(src, name + '_labels.npy')).astype(np.int32))
        print(f'[rank {rank}] {args.split}/{name}: {len(imgs)} images x {len(views)} views', flush=True)
    print(f'[rank {rank}] done', flush=True)


if __name__ == '__main__':
    main()
