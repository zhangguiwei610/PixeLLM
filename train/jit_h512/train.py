"""Training of the 512x512 decoder (JiT-H/32 with the code context; torchrun, one process per GPU).
  --mode imagenet: ImageNet, class-conditional; starts from init_from_official.py
      torchrun --nproc_per_node 8 train/jit_h512/train.py --mode imagenet --data_path data/imagenet256 \
          --init runs/jit_h512/init.pth --output_dir runs/jit_h512/train
  --mode t2i: (image, prompt) data without class input; starts from --init (an export.py directory or a
  training checkpoint); the codes of 10 % of the images are replaced by the learned null context (guidance on the codes)
      torchrun --nproc_per_node 8 train/jit_h512/train.py --mode t2i --data_path data/t2i \
          --init runs/jit_h512/export --output_dir runs/t2i/jit_h512
Every image is used at 512x512 (the network's target) and at 256x256, where it is encoded online into its 4 x 64 codes
with the frozen codebooks; one random horizontal flip is shared by both. Loss: the flow matching of JiT (x-prediction,
v-loss). ImageNet labels are dropped to the null label with probability 0.1.
Data (train/data/prepare_imagenet.py --jpeg512, train/data/prepare_t2i.py): <data_path>/<s>256/<name>.npy uint8
[N, 256, 256, 3] + <name>_labels.npy, and <data_path>/<s>512jpg/<name>.jpgbin + <name>_jpgoff.npy (s = train for
ImageNet, t2i for --mode t2i); the 512 crop is center_crop_arr(decoded image, 512).
Resumes from <output_dir>/checkpoint-last.pth when it exists; export.py turns one EMA into a decoder directory."""
import argparse
import copy
import glob
import io
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'data'))
from model import MODEL_CONFIGS, TrainJiTH512  # noqa: E402
from prepare_imagenet import center_crop_arr  # noqa: E402

DEFAULTS = {'imagenet': dict(epochs=40, ctx_drop_prob=0.0, seed=1205, split='train'),
            't2i': dict(epochs=25, ctx_drop_prob=0.1, seed=1206, split='t2i')}


def get_args():
    p = argparse.ArgumentParser('PixeLLM 512 decoder training')
    p.add_argument('--mode', required=True, choices=['imagenet', 't2i'])
    p.add_argument('--data_path', required=True)
    p.add_argument('--init', default='', help='initial weights (checkpoint or export.py directory); ignored when resuming')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--epochs', default=None, type=int, help='[imagenet 40, t2i 25]')
    p.add_argument('--warmup_epochs', default=1, type=int)
    p.add_argument('--batch_size', default=256, type=int, help='per GPU (8 GPUs x 256 = 2048)')
    p.add_argument('--lr', default=2e-4, type=float, help='constant learning rate after the warmup (total batch 2048)')
    p.add_argument('--attn_dropout', default=0.0, type=float)
    p.add_argument('--proj_dropout', default=0.2, type=float)
    p.add_argument('--label_drop_prob', default=0.1, type=float, help='imagenet: label -> null label')
    p.add_argument('--ctx_drop_prob', default=None, type=float, help='codes -> null context [imagenet 0, t2i 0.1]')
    p.add_argument('--P_mean', default=-0.8, type=float)
    p.add_argument('--P_std', default=0.8, type=float)
    p.add_argument('--noise_scale', default=2.0, type=float)
    p.add_argument('--t_eps', default=0.05, type=float)
    p.add_argument('--ema_decay1', default=0.9999, type=float)
    p.add_argument('--ema_decay2', default=0.9996, type=float)
    p.add_argument('--hflip', default=True, action=argparse.BooleanOptionalAction, help='random horizontal flip')
    p.add_argument('--seed', default=None, type=int)
    p.add_argument('--num_workers', default=16, type=int)
    p.add_argument('--save_last_freq', default=1, type=int, help='epochs between checkpoint-last.pth')
    p.add_argument('--save_ckpt_freq', default=5, type=int, help='epochs between kept checkpoint-ep{N}.pth (0: off)')
    p.add_argument('--log_freq', default=100, type=int)
    args = p.parse_args()
    for k, v in DEFAULTS[args.mode].items():
        if k != 'split' and getattr(args, k) is None:
            setattr(args, k, v)
    args.split = DEFAULTS[args.mode]['split']
    return args


class Pairs512(torch.utils.data.Dataset):
    """(uint8 [3, 512, 512], label, uint8 [3, 256, 256]) of the images of <root>/<split>256 and <split>512jpg"""
    def __init__(self, root, split, hflip=True):
        d256, djpg = os.path.join(root, f'{split}256'), os.path.join(root, f'{split}512jpg')
        names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d256, '*.npy'))
                       if not f.endswith('_labels.npy'))
        assert names, f'no shards in {d256}'
        self.f256 = [os.path.join(d256, n + '.npy') for n in names]
        self.fjpg = [os.path.join(djpg, n) for n in names]
        self.labels = [np.load(os.path.join(d256, n + '_labels.npy')) for n in names]
        for f, l in zip(self.fjpg, self.labels):
            assert len(np.load(f + '_jpgoff.npy', mmap_mode='r')) == len(l) + 1, f'{f}: missing or incomplete 512 images'
        self.offsets = np.concatenate([[0], np.cumsum([len(l) for l in self.labels])])
        self.hflip = hflip
        self.a256 = self.bins = self.offs = None

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, idx):
        if self.a256 is None:
            self.a256 = [np.load(f, mmap_mode='r') for f in self.f256]
            self.bins = [np.memmap(f + '.jpgbin', np.uint8, 'r') for f in self.fjpg]
            self.offs = [np.load(f + '_jpgoff.npy') for f in self.fjpg]
        s = int(np.searchsorted(self.offsets, idx, side='right') - 1)
        j = idx - self.offsets[s]
        img256 = np.asarray(self.a256[s][j])
        blob = self.bins[s][self.offs[s][j]:self.offs[s][j + 1]].tobytes()
        img512 = np.array(center_crop_arr(Image.open(io.BytesIO(blob)).convert('RGB'), 512))
        if self.hflip and torch.rand(()).item() < 0.5:
            img256, img512 = img256[:, ::-1], img512[:, ::-1]
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))  # noqa: E731
        return to_t(img512), int(self.labels[s][j]), to_t(img256)


class Denoiser512(nn.Module):
    """training loss; forward(x512 in [-1, 1], labels, uint8 img256)"""
    def __init__(self, net, args):
        super().__init__()
        self.net = net
        self.class_cond = net.class_cond
        self.null_label = net.num_classes
        self.label_drop_prob, self.ctx_drop_prob = args.label_drop_prob, args.ctx_drop_prob
        self.P_mean, self.P_std = args.P_mean, args.P_std
        self.noise_scale, self.t_eps = args.noise_scale, args.t_eps

    def forward(self, x, labels, img256):
        xc = img256.float().div(255).mul(2).sub(1)
        drop = torch.rand(x.shape[0], device=x.device) < self.ctx_drop_prob if self.ctx_drop_prob > 0 else None
        ctx = self.net.codes_to_context(self.net.encode(xc))
        if drop is not None:
            ctx = torch.where(drop.view(-1, 1, 1), self.net.null_ctx.to(ctx.dtype).expand_as(ctx), ctx)
        y = None
        if self.class_cond:
            ldrop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
            y = torch.where(ldrop, torch.full_like(labels, self.null_label), labels)
        t = torch.sigmoid(torch.randn(x.shape[0], device=x.device) * self.P_std + self.P_mean).view(-1, 1, 1, 1)
        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e  # t = 1: clean image, t = 0: noise
        v = (x - z) / (1 - t).clamp_min(self.t_eps)
        x_pred = self.net(z, t.flatten(), ctx, y)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)
        return ((v - v_pred) ** 2).mean(dim=(1, 2, 3)).mean()


def load_init(path):
    """state dict of a training checkpoint (its live weights) or of an export.py directory"""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file
        return load_file(str(path / 'model.safetensors'))
    return torch.load(path, map_location='cpu', weights_only=True)['model']


def adjust_lr(optimizer, epoch, args):
    lr = args.lr * epoch / args.warmup_epochs if epoch < args.warmup_epochs else args.lr
    for group in optimizer.param_groups:
        group['lr'] = lr
    return lr


def ema_state(net, ema_params):
    state = net.state_dict()
    for (name, _), value in zip(net.named_parameters(), ema_params):
        state[name] = value
    return state


def save_checkpoint(path, net, ema1, ema2, optimizer, epoch, args, config):
    if dist.get_rank() != 0:
        return
    ckpt = {'model': net.state_dict(), 'ema1': ema_state(net, ema1), 'ema2': ema_state(net, ema2),
            'optimizer': optimizer.state_dict(), 'epoch': epoch, 'args': vars(args), 'config': config, 'mode': args.mode}
    tmp = path.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    tmp.replace(path)


def main():
    args = get_args()
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda')
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cudnn.benchmark = True
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = Pairs512(args.data_path, args.split, hflip=args.hflip)
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
                                         num_workers=args.num_workers, pin_memory=True, drop_last=True,
                                         persistent_workers=args.num_workers > 0)
    config = MODEL_CONFIGS[args.mode]
    net = TrainJiTH512(attn_drop=args.attn_dropout, proj_drop=args.proj_dropout, **config)
    for p in net.codebooks():
        p.requires_grad_(False)
    if not net.class_cond:
        net.in_context_posemb.requires_grad_(False)  # no in-context class tokens without class input
    if args.ctx_drop_prob == 0:
        net.null_ctx.requires_grad_(False)  # the null context is only used with code dropout
    model = Denoiser512(net, args).to(device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    last = out / 'checkpoint-last.pth'
    start_epoch = 0
    if last.exists():
        ckpt = torch.load(last, map_location='cpu', weights_only=True)
        net.load_state_dict(ckpt['model'])
        ema1 = [ckpt['ema1'][name].to(device) for name, _ in net.named_parameters()]
        ema2 = [ckpt['ema2'][name].to(device) for name, _ in net.named_parameters()]
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        print(f'resumed from {last} (epoch {ckpt["epoch"]})')
        del ckpt
    else:
        assert args.init, '--init is required for a new run'
        net.load_state_dict(load_init(args.init), strict=True)
        ema1 = copy.deepcopy([p.detach() for p in net.parameters()])
        ema2 = copy.deepcopy([p.detach() for p in net.parameters()])
        print(f'initialized from {args.init}')
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    if rank == 0:
        print(json.dumps(vars(args)), f'{len(dataset)} images, {len(loader)} steps/epoch', flush=True)
        (out / 'args.json').write_text(json.dumps(vars(args), indent=1))

    params = list(net.parameters())
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        t0, seen = time.time(), 0
        for step, (x, labels, img256) in enumerate(loader):
            lr = adjust_lr(optimizer, epoch + step / len(loader), args)
            x = x.to(device, non_blocking=True).float().div_(255) * 2.0 - 1.0
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = ddp(x, labels.to(device, non_blocking=True), img256.to(device, non_blocking=True))
            if not math.isfinite(loss.item()):
                raise RuntimeError(f'loss is {loss.item()} at epoch {epoch} step {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():  # ema = decay * ema + (1 - decay) * weights, as JiT
                for ema, decay in ((ema1, args.ema_decay1), (ema2, args.ema_decay2)):
                    torch._foreach_mul_(ema, decay)
                    torch._foreach_add_(ema, params, alpha=1 - decay)
            seen += x.shape[0] * world
            if step % args.log_freq == 0 or step == len(loader) - 1:
                value = loss.detach().clone()
                dist.all_reduce(value)
                if rank == 0:
                    rec = dict(epoch=epoch, step=step, loss=value.item() / world, lr=lr,
                               img_per_s=seen / (time.time() - t0), mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
                    print(json.dumps(rec), flush=True)
                    with open(out / 'log.jsonl', 'a') as f:
                        f.write(json.dumps(rec) + '\n')
        if (epoch + 1) % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            save_checkpoint(last, net, ema1, ema2, optimizer, epoch, args, config)
        if args.save_ckpt_freq and (epoch + 1) % args.save_ckpt_freq == 0:
            save_checkpoint(out / f'checkpoint-ep{epoch + 1}.pth', net, ema1, ema2, optimizer, epoch, args, config)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
