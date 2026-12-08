"""torchrun helpers and the fixed per-image decoding noise."""
import os

import numpy as np
import torch


def setup_distributed():
    """one process per GPU (torchrun); TF32 off, as for all reported numbers. Returns (rank, world_size)."""
    import torch.distributed as dist
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(8)
    if 'RANK' not in os.environ:  # plain `python script.py`: a single process
        os.environ.update(RANK='0', WORLD_SIZE='1', MASTER_ADDR='127.0.0.1', MASTER_PORT=os.environ.get('MASTER_PORT', '29581'))
    dist.init_process_group('gloo')
    return dist.get_rank(), dist.get_world_size()


def fixed_noise(rows, seed, device='cuda', size=256):
    """initial noise of image `row`: its own CPU generator, so every image keeps its noise for any batch layout"""
    return torch.stack([torch.randn(3, size, size, generator=torch.Generator().manual_seed(seed * 100000000 + 1000000 + int(r)))
                        for r in rows]).to(device)


def save_array(path, data):
    tmp = path.with_name(path.stem + '.tmp.npy')
    np.save(tmp, data)
    tmp.replace(path)
