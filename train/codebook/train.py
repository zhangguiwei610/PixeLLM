"""Training of the 4 codebooks (LL, LH, HL, HH; 16,384 x 768 each) that define the PixeLLM image codes, on ImageNet
256x256 (torchrun, one process per GPU).
  torchrun --nproc_per_node 8 train/codebook/train.py --data_path data/imagenet256 --output_dir runs/codebook
1. initialization: --init_images distinct training images (random horizontal flips, --seed), entries sampled from their
   band vectors, then --init_iters k-means (Lloyd) iterations over all of them.
2. online phase: --epochs epochs over the training set (global batch 8 x 512 = 4096 images, random horizontal flips);
   every step assigns each band vector to its nearest entry and updates the codebooks by EMA (decay 0.99, Laplace
   smoothing); entries whose EMA usage falls below 0.25 x the mean usage are replaced by random vectors of the batch.
checkpoint-last.pth is written after the initialization and after every epoch (training resumes from it);
checkpoint-ep{N}.pth every --save_ckpt_freq epochs. log.jsonl: per band usage share, perplexity / K and relative
quantization error ||x - q||^2 / ||x||^2 of the logged batch. export.py writes the codebook file used by
train/ar/ and train/jit_h/."""
import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vq import BANDS, EMACodebook, band_vectors, code_stats  # noqa: E402


def get_args():
    p = argparse.ArgumentParser('PixeLLM codebook training')
    p.add_argument('--data_path', required=True, help='directory with train256/ (train/data/prepare_imagenet.py)')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--codebook_size', default=16384, type=int)
    p.add_argument('--init_images', default=100000, type=int, help='images of the k-means initialization')
    p.add_argument('--init_iters', default=20, type=int, help='k-means (Lloyd) iterations')
    p.add_argument('--epochs', default=60, type=int, help='epochs of the online phase')
    p.add_argument('--batch_size', default=512, type=int, help='per GPU (8 GPUs x 512 = 4096)')
    p.add_argument('--decay', default=0.99, type=float)
    p.add_argument('--dead_code_rel', default=0.25, type=float, help='replacement threshold, relative to the mean usage')
    p.add_argument('--hflip', default=True, action=argparse.BooleanOptionalAction, help='random horizontal flip')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--num_workers', default=12, type=int)
    p.add_argument('--save_ckpt_freq', default=10, type=int, help='epochs between kept checkpoint-ep{N}.pth (0: off)')
    p.add_argument('--log_freq', default=100, type=int)
    return p.parse_args()


class ShardDataset(torch.utils.data.Dataset):
    """uint8 shards <root>/train256/<name>.npy [N, H, W, 3] (+ <name>_labels.npy), memory-mapped per worker; returns a
    uint8 (3, H, W) tensor, randomly flipped with hflip"""
    def __init__(self, root, hflip=True):
        self.files = sorted(f for f in glob.glob(os.path.join(root, 'train256', '*.npy')) if not f.endswith('_labels.npy'))
        assert self.files, f'no shards in {root}/train256'
        sizes = [len(np.load(f[:-4] + '_labels.npy', mmap_mode='r')) for f in self.files]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.hflip = hflip
        self.arrays = None

    def __len__(self):
        return int(self.offsets[-1])

    def image(self, idx, flip):
        if self.arrays is None:
            self.arrays = [np.load(f, mmap_mode='r') for f in self.files]
        s = int(np.searchsorted(self.offsets, idx, side='right') - 1)
        img = np.asarray(self.arrays[s][idx - self.offsets[s]])
        if flip:
            img = img[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))

    def __getitem__(self, idx):
        return self.image(idx, self.hflip and torch.rand(()).item() < 0.5)


def save(path, books, epoch, args):
    tmp = Path(str(path) + '.tmp')
    torch.save({'codebooks': {b: book.state_dict() for b, book in zip(BANDS, books)}, 'epoch': epoch,
                'args': vars(args)}, tmp)
    tmp.replace(path)


def log(out, rank, rec):
    if rank == 0:
        print(json.dumps(rec), flush=True)
        with open(out / 'log.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')


@torch.no_grad()
def initialize(dataset, books, args, rank, world, device, out):
    """k-means initialization on --init_images distinct images (each rank holds every world-th of them)"""
    rng = np.random.default_rng(args.seed)
    n = min(args.init_images, len(dataset))
    chosen = np.sort(rng.choice(len(dataset), n, replace=False))
    flips = rng.random(n) < 0.5 if args.hflip else np.zeros(n, bool)
    mine = np.arange(n)[rank::world]
    vecs = [[] for _ in BANDS]
    for start in range(0, len(mine), 256):
        rows = mine[start:start + 256]
        x = torch.stack([dataset.image(int(chosen[r]), bool(flips[r])) for r in rows]).to(device)
        for v, band in zip(vecs, band_vectors(x)):
            v.append(band)
    vecs = [torch.cat(v) for v in vecs]
    torch.manual_seed(args.seed * 1000 + rank)
    torch.cuda.manual_seed(args.seed * 1000 + rank)
    for name, book, flat in zip(BANDS, books, vecs):
        t0 = time.time()
        book.sample_init_(flat)
        book.lloyd_(flat, args.init_iters)
        usage, ppl, err = code_stats(flat, book.nearest(flat), book.embed, book.size)
        log(out, rank, {'phase': 'init', 'band': name, 'images': n, 'iterations': args.init_iters, 'usage': usage,
                        'perplexity_over_k': ppl, 'rel_error': err, 'seconds': time.time() - t0})
        book.start_ema_()
    del vecs
    torch.cuda.empty_cache()


def main():
    args = get_args()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('nccl')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (out / 'args.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    dataset = ShardDataset(args.data_path, args.hflip)
    books = [EMACodebook(args.codebook_size, 768, args.decay, dead_code_rel=args.dead_code_rel, device=device)
             for _ in BANDS]
    last = out / 'checkpoint-last.pth'
    if last.exists():
        ck = torch.load(last, map_location='cpu')
        for b, book in zip(BANDS, books):
            book.load_state_dict(ck['codebooks'][b])
        start_epoch = ck['epoch'] + 1
        log(out, rank, {'resume': str(last), 'next_epoch': start_epoch})
    else:
        initialize(dataset, books, args, rank, world, device, out)
        if rank == 0:
            save(last, books, -1, args)
        start_epoch = 0
    torch.manual_seed(args.seed * 1000 + 100 + rank + start_epoch * world)
    torch.cuda.manual_seed(args.seed * 1000 + 100 + rank + start_epoch * world)
    sampler = torch.utils.data.DistributedSampler(dataset, world, rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                                         num_workers=args.num_workers, pin_memory=True,
                                         persistent_workers=args.num_workers > 0)
    steps = len(loader)
    if rank == 0:
        print(f'{len(dataset)} images, {world} GPUs x {args.batch_size} = {world * args.batch_size} per step, '
              f'{steps} steps per epoch', flush=True)
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        t0 = time.time()
        for step, x in enumerate(loader):
            flats = band_vectors(x.to(device, non_blocking=True))
            logging = step % args.log_freq == 0 or step == steps - 1
            rec = {'epoch': epoch, 'step': step}
            for name, book, flat in zip(BANDS, books, flats):
                ind = book.nearest(flat)
                if logging:  # statistics of this batch before the update
                    usage, ppl, err = code_stats(flat, ind, book.embed, book.size)
                    rec[name] = {'usage': round(usage, 5), 'perplexity_over_k': round(ppl, 5), 'rel_error': round(err, 5),
                                 'replaced': book.num_replaced}
                    book.num_replaced = 0
                book.update_(flat, ind)
            if logging:
                rec['img_per_s'] = round((step + 1) * args.batch_size * world / (time.time() - t0), 1)
                log(out, rank, rec)
        if rank == 0:
            save(last, books, epoch, args)
            if args.save_ckpt_freq and (epoch + 1) % args.save_ckpt_freq == 0:
                save(out / f'checkpoint-ep{epoch + 1}.pth', books, epoch, args)
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
