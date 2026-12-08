"""Training of PixeLLM-JiT-H on ImageNet 256x256 (torchrun, one process per GPU).
  torchrun --nproc_per_node 8 train/jit_h/train.py --data_path data/imagenet256 --init runs/jit_h/init.pth \
      --output_dir runs/jit_h/train
The decoder learns p(image | class, codes of the image): each clean training image is encoded online into its 4 x 64
codes with the frozen codebooks (TrainJiTH.encode), the codes are turned into the 256 context tokens, and the network
is trained with the flow-matching loss of JiT (x-prediction, v-loss). Class labels are dropped to the null label with
probability 0.1 for classifier-free guidance; the codes are always given.
Data: <data_path>/train256/<name>.npy uint8 [N, 256, 256, 3] center crops + <name>_labels.npy [N].
Resumes from <output_dir>/checkpoint-last.pth when it exists. Checkpoints hold the weights, both EMAs and the
optimizer; export.py turns one EMA into a PixeLLM-JiT-H directory (config.json + model.safetensors)."""
import argparse
import copy
import glob
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import MODEL_CONFIG, TrainJiTH  # noqa: E402


def get_args():
    p = argparse.ArgumentParser('PixeLLM-JiT-H training')
    p.add_argument('--data_path', required=True, help='directory with train256/')
    p.add_argument('--init', default='', help='initial checkpoint (init_from_official.py); ignored when resuming')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--epochs', default=40, type=int)
    p.add_argument('--warmup_epochs', default=5, type=int)
    p.add_argument('--batch_size', default=128, type=int, help='per GPU (8 GPUs x 128 = 1024)')
    p.add_argument('--blr', default=5e-5, type=float, help='lr = blr * total batch size / 256')
    p.add_argument('--lr', default=None, type=float, help='absolute lr (overrides --blr)')
    p.add_argument('--attn_dropout', default=0.0, type=float)
    p.add_argument('--proj_dropout', default=0.2, type=float)
    p.add_argument('--label_drop_prob', default=0.1, type=float)
    p.add_argument('--P_mean', default=-0.8, type=float)
    p.add_argument('--P_std', default=0.8, type=float)
    p.add_argument('--noise_scale', default=1.0, type=float)
    p.add_argument('--t_eps', default=0.05, type=float)
    p.add_argument('--ema_decay1', default=0.9999, type=float)
    p.add_argument('--ema_decay2', default=0.9996, type=float)
    p.add_argument('--hflip', default=True, action=argparse.BooleanOptionalAction, help='random horizontal flip')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--num_workers', default=12, type=int)
    p.add_argument('--save_last_freq', default=1, type=int, help='epochs between checkpoint-last.pth')
    p.add_argument('--save_ckpt_freq', default=10, type=int, help='epochs between kept checkpoint-ep{N}.pth (0: off)')
    p.add_argument('--log_freq', default=100, type=int)
    return p.parse_args()


class ShardDataset(torch.utils.data.Dataset):
    """center-cropped uint8 shards <root>/train256/<name>.npy [N, H, W, 3] + <name>_labels.npy, memory-mapped per
    worker; returns a uint8 (3, H, W) tensor (randomly flipped with hflip) and the class label"""
    def __init__(self, root, hflip=True):
        self.files = sorted(f for f in glob.glob(os.path.join(root, 'train256', '*.npy')) if not f.endswith('_labels.npy'))
        assert self.files, f'no shards in {root}/train256'
        self.labels = [np.load(f[:-4] + '_labels.npy') for f in self.files]
        self.offsets = np.concatenate([[0], np.cumsum([len(l) for l in self.labels])])
        self.hflip = hflip
        self.arrays = None

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, idx):
        if self.arrays is None:
            self.arrays = [np.load(f, mmap_mode='r') for f in self.files]
        s = int(np.searchsorted(self.offsets, idx, side='right') - 1)
        j = idx - self.offsets[s]
        img = np.asarray(self.arrays[s][j])
        if self.hflip and torch.rand(()).item() < 0.5:
            img = img[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), int(self.labels[s][j])


class Denoiser(nn.Module):
    """training loss of the decoder; forward(x, labels) with clean images x in [-1, 1]"""
    def __init__(self, net, args):
        super().__init__()
        self.net = net
        self.null_label = net.num_classes
        self.label_drop_prob = args.label_drop_prob
        self.P_mean, self.P_std = args.P_mean, args.P_std
        self.noise_scale, self.t_eps = args.noise_scale, args.t_eps

    def context(self, x):
        """the 256 context tokens of the clean images (codes of the frozen codebooks), fp32"""
        return self.net.codes_to_context(self.net.encode(x))

    def flow_loss(self, x, ctx, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        labels = torch.where(drop, torch.full_like(labels, self.null_label), labels)
        t = torch.sigmoid(torch.randn(x.shape[0], device=x.device) * self.P_std + self.P_mean).view(-1, 1, 1, 1)
        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e  # t = 1: clean image, t = 0: noise
        v = (x - z) / (1 - t).clamp_min(self.t_eps)
        x_pred = self.net(z, t.flatten(), ctx, labels)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)
        return ((v - v_pred) ** 2).mean(dim=(1, 2, 3)).mean()

    def forward(self, x, labels):
        return self.flow_loss(x, self.context(x), labels)


def adjust_lr(optimizer, epoch, args):
    """linear warmup over warmup_epochs (per iteration), then constant"""
    lr = args.lr * epoch / args.warmup_epochs if epoch < args.warmup_epochs else args.lr
    for group in optimizer.param_groups:
        group['lr'] = lr
    return lr


def ema_state(net, ema_params):
    state = net.state_dict()
    for (name, _), value in zip(net.named_parameters(), ema_params):
        state[name] = value
    return state


def save_checkpoint(path, net, ema1, ema2, optimizer, epoch, args):
    if dist.get_rank() != 0:
        return
    ckpt = {'model': net.state_dict(), 'ema1': ema_state(net, ema1), 'ema2': ema_state(net, ema2),
            'optimizer': optimizer.state_dict(), 'epoch': epoch, 'args': vars(args), 'config': MODEL_CONFIG}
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
    cudnn.benchmark = True
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = ShardDataset(args.data_path, hflip=args.hflip)
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
                                         num_workers=args.num_workers, pin_memory=True, drop_last=True)

    net = TrainJiTH(attn_drop=args.attn_dropout, proj_drop=args.proj_dropout, **MODEL_CONFIG)
    model = Denoiser(net, args).to(device)
    if args.lr is None:
        args.lr = args.blr * args.batch_size * world / 256
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)  # as JiT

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
        net.load_state_dict(torch.load(args.init, map_location='cpu', weights_only=True)['model'])
        ema1 = copy.deepcopy([p.detach() for p in net.parameters()])
        ema2 = copy.deepcopy([p.detach() for p in net.parameters()])
        print(f'initialized from {args.init}')
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
    if rank == 0:
        print(json.dumps(vars(args)), f'{len(dataset)} images, {len(loader)} steps/epoch, lr {args.lr:.2e}', flush=True)
        (out / 'args.json').write_text(json.dumps(vars(args), indent=1))

    params = list(net.parameters())
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        t0, seen = time.time(), 0
        for step, (x, labels) in enumerate(loader):
            lr = adjust_lr(optimizer, epoch + step / len(loader), args)
            x = x.to(device, non_blocking=True).float().div_(255) * 2.0 - 1.0
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = ddp(x, labels.to(device, non_blocking=True))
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
            save_checkpoint(last, net, ema1, ema2, optimizer, epoch, args)
        if args.save_ckpt_freq and (epoch + 1) % args.save_ckpt_freq == 0:
            save_checkpoint(out / f'checkpoint-ep{epoch + 1}.pth', net, ema1, ema2, optimizer, epoch, args)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
