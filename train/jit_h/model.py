# Training version of PixeLLM-JiT-H: the network of pixellm/jit_h.py with the dropout and the fp32 attention of JiT
# training (https://github.com/LTH14/JiT, MIT License), and the online code encoder that turns clean images into the
# 4 x 64 codes of the frozen codebooks. Parameter names and shapes are those of pixellm.jit_h.JiTH.
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pixellm.jit_h import JiTH, modulate  # noqa: E402
from pixellm.model_util import RMSNorm  # noqa: E402

# architecture of PixeLLM-JiT-H (weights/PixeLLM-JiT-H/config.json) and the default sampler written by export.py
MODEL_CONFIG = dict(input_size=256, patch_size=16, in_channels=3, hidden_size=1280, depth=32, num_heads=16,
                    mlp_ratio=4.0, bottleneck_dim=256, ctx_dim=768, codebook_size=16384, num_classes=1001,
                    in_context_len=32, in_context_start=4, ctx_level=0.0)
SAMPLING_CONFIG = dict(method='heun', steps=50, cfg=3.0, cfg_interval=[0.1, 1.0], t_eps=0.05, noise_scale=1.0)


def attention(q, k, v, dropout_p=0.0):
    """attention of JiT training: logits and softmax in fp32"""
    scale = 1 / math.sqrt(q.size(-1))
    with torch.autocast('cuda', enabled=False):
        weight = q.float() @ k.float().transpose(-2, -1) * scale
    weight = torch.softmax(weight, dim=-1)
    weight = torch.dropout(weight, dropout_p, train=True)
    return weight @ v


class Attention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = rope(self.q_norm(q))
        k = rope(self.k_norm(k))
        x = attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0, bias=True):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.ffn_dropout(F.silu(x1) * x2))


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio), drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    @torch.compile
    def forward(self, x, c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.unsqueeze(1), gate_mlp.unsqueeze(1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


def haar_dwt2d(x):
    """one-level orthonormal 2D Haar transform over the token grid, in fp32 (inverse: pixellm.jit_h.haar_idwt2d).
    x (N, T, D), row-major -> 4 sub-bands (LL, LH, HL, HH), each (N, T/4, D)"""
    n, t, d = x.shape
    h = w = int(t ** 0.5)
    x = x.float().reshape(n, h, w, d)
    a, b = x[:, 0::2, 0::2], x[:, 0::2, 1::2]
    c, e = x[:, 1::2, 0::2], x[:, 1::2, 1::2]
    bands = ((a + b + c + e) * 0.5, (a - b + c - e) * 0.5, (a + b - c - e) * 0.5, (a - b - c + e) * 0.5)
    return [band.reshape(n, -1, d) for band in bands]


class TrainJiTH(JiTH):
    """JiT-H/16 with a code context, for training: JiT dropout (attention and MLP projections of the middle half of
    the blocks), fp32 attention, and encode() from clean images to codes."""
    def __init__(self, attn_drop=0.0, proj_drop=0.0, **config):
        super().__init__(**config)
        depth, hidden_size = len(self.blocks), self.pos_embed.shape[-1]
        num_heads = self.blocks[0].attn.num_heads
        mlp_ratio = config.get('mlp_ratio', 4.0)
        middle = lambda i: depth // 4 <= i < depth // 4 * 3
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio, attn_drop=attn_drop if middle(i) else 0.0,
                     proj_drop=proj_drop if middle(i) else 0.0)
            for i in range(depth)])

    @torch.no_grad()
    def encode(self, img, chunk=8192):
        """clean images (N, 3, H, W) in [-1, 1] -> codes (N, 4, 64): 16 x 16 pixel patches (768 values, channel-major)
        -> Haar transform over the 16 x 16 patch grid -> nearest code (L2) of each band's codebook. fp32 throughout."""
        with torch.autocast('cuda', enabled=False):
            patches = F.unfold(img.float(), self.patch_size, stride=self.patch_size).transpose(1, 2)
            codes = []
            for band, book in zip(haar_dwt2d(patches), self.codebooks()):
                book = book.float()
                e2 = book.pow(2).sum(-1)
                flat = band.reshape(-1, band.shape[-1])
                ids = torch.cat([torch.addmm(e2.unsqueeze(0), x, book.t(), beta=1.0, alpha=-2.0).argmin(dim=-1)
                                 for x in flat.split(chunk)])
                codes.append(ids.view(band.shape[0], -1))
        return torch.stack(codes, dim=1)

