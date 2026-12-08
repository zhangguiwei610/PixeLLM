# Codebooks of the PixeLLM image codes: one Euclidean codebook per Haar band (LL, LH, HL, HH), 16,384 x 768 each.
# An image in [-1, 1] is split into 16 x 16 pixel patches (768-d, (c, i, j) order, F.unfold); a one-level orthonormal
# Haar transform over the 16 x 16 patch grid gives 4 bands of 8 x 8 vectors, and each vector is coded by its nearest
# (L2) entry in the codebook of its band.
# Training: k-means (Lloyd) initialization, then EMA codebook updates with Laplace smoothing and replacement of rarely
# used codes, following the EuclideanCodebook of vector-quantize-pytorch (https://github.com/lucidrains/
# vector-quantize-pytorch, MIT License). Statistics are all-reduced and replacements broadcast, so that the codebooks
# stay identical on all ranks.
import torch
import torch.distributed as dist
import torch.nn.functional as F

BANDS = ('LL', 'LH', 'HL', 'HH')
PATCH_SIZE = 16


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def all_reduce_(t):
    if is_distributed():
        dist.all_reduce(t)
    return t


def broadcast_(t, src=0):
    if is_distributed():
        dist.broadcast(t, src)
    return t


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
def band_vectors(x):
    """uint8 images (B, 3, 256, 256) on the GPU -> 4 tensors (B * 64, 768) fp32, bands LL, LH, HL, HH"""
    img = x.float().div_(255) * 2 - 1
    tokens = F.unfold(img, PATCH_SIZE, stride=PATCH_SIZE).transpose(1, 2)
    return [band.reshape(-1, band.shape[-1]) for band in haar_dwt2d(tokens)]


def laplace_smoothing(x, n_categories, eps=1e-5):
    return (x + eps) / (x.sum() + n_categories * eps)


class EMACodebook:
    """one band's codebook: embed (K, D), EMA statistics cluster_size (K,) and embed_avg (K, D)"""

    def __init__(self, size=16384, dim=768, decay=0.99, eps=1e-5, dead_code_rel=0.25, chunk=8192, device='cuda'):
        self.size, self.dim, self.decay, self.eps = size, dim, decay, eps
        self.dead_code_rel, self.chunk = dead_code_rel, chunk
        self.embed = torch.zeros(size, dim, device=device)
        self.embed_avg = torch.zeros(size, dim, device=device)
        self.cluster_size = torch.ones(size, device=device)
        self.num_replaced = 0

    def state_dict(self):
        return {'embed': self.embed.cpu(), 'embed_avg': self.embed_avg.cpu(), 'cluster_size': self.cluster_size.cpu()}

    def load_state_dict(self, sd):
        for k in ('embed', 'embed_avg', 'cluster_size'):
            getattr(self, k).copy_(sd[k])

    @torch.no_grad()
    def nearest(self, flat):
        e2 = self.embed.pow(2).sum(-1)
        return torch.cat([torch.addmm(e2.unsqueeze(0), x, self.embed.t(), beta=1.0, alpha=-2.0).argmin(dim=-1)
                          for x in flat.split(self.chunk)])

    @torch.no_grad()
    def sample_init_(self, flat):
        """initial entries: random input vectors, drawn on every rank and gathered (identical on all ranks)"""
        world = dist.get_world_size() if is_distributed() else 1
        per_rank = -(-self.size // world)
        n = flat.shape[0]
        idx = torch.randperm(n, device=flat.device)[:per_rank] if n >= per_rank else \
            torch.randint(0, n, (per_rank,), device=flat.device)
        local = flat[idx].contiguous()
        if world > 1:
            gathered = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(gathered, local)
            means = torch.cat(gathered)[:self.size].contiguous()
        else:
            means = local[:self.size]
        self.embed.copy_(broadcast_(means))

    @torch.no_grad()
    def lloyd_(self, flat, iterations):
        """k-means iterations on the (distributed) vectors flat; empty clusters keep their entry"""
        for _ in range(iterations):
            ids = self.nearest(flat)
            counts = all_reduce_(torch.bincount(ids, minlength=self.size).float())
            sums = all_reduce_(torch.zeros_like(self.embed).index_add_(0, ids, flat))
            self.embed.copy_(torch.where((counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], self.embed))

    @torch.no_grad()
    def start_ema_(self):
        """EMA statistics for the online phase: unit usage per entry, embed_avg = embed"""
        self.cluster_size.fill_(1.0)
        self.embed_avg.copy_(self.embed)

    @torch.no_grad()
    def update_(self, flat, ind):
        """one EMA step with the batch vectors flat and their codes ind, then replacement of rarely used entries"""
        counts = all_reduce_(torch.bincount(ind, minlength=self.size).float())
        sums = all_reduce_(torch.zeros_like(self.embed_avg).index_add_(0, ind, flat))
        self.cluster_size.lerp_(counts, 1 - self.decay)
        self.embed_avg.lerp_(sums, 1 - self.decay)
        cluster_size = laplace_smoothing(self.cluster_size, self.size, self.eps) * self.cluster_size.sum()
        centers = self.embed_avg / cluster_size.unsqueeze(-1)
        self.embed.copy_(torch.where((counts > 0).unsqueeze(-1), centers, self.embed))  # unobserved entries stay
        self.expire_(flat)
        return counts

    @torch.no_grad()
    def expire_(self, flat):
        """entries whose EMA usage is below dead_code_rel x the mean usage are replaced by random batch vectors"""
        if self.dead_code_rel <= 0:
            return
        thr = self.dead_code_rel * self.cluster_size.mean().item()
        dead = self.cluster_size < thr
        num_dead = int(dead.sum().item())
        if num_dead == 0:
            return
        dead_idx = dead.nonzero(as_tuple=True)[0]
        num_rep = min(num_dead, flat.shape[0])
        if num_rep < num_dead:
            perm = broadcast_(torch.randperm(num_dead, device=flat.device)[:num_rep])
            dead_idx = dead_idx[perm]
        sampled = broadcast_(flat[torch.randperm(flat.shape[0], device=flat.device)[:num_rep]].contiguous())
        self.num_replaced += num_rep
        self.embed[dead_idx] = sampled
        self.cluster_size[dead_idx] = thr
        self.embed_avg[dead_idx] = sampled * thr


@torch.no_grad()
def code_stats(flat, ind, embed, size):
    """(usage share, perplexity / K, relative quantization error) of one band over all ranks"""
    counts = all_reduce_(torch.bincount(ind, minlength=size).double())
    err = all_reduce_((flat - embed[ind]).pow(2).sum(dtype=torch.float64).reshape(1))
    energy = all_reduce_(flat.pow(2).sum(dtype=torch.float64).reshape(1))
    p = counts / counts.sum()
    nz = p[p > 0]
    perplexity = torch.exp(-(nz * nz.log()).sum()).item()
    return (counts > 0).double().mean().item(), perplexity / size, (err / energy).item()
