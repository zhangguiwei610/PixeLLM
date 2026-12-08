# Training version of the 512x512 decoder: the network of pixellm/jit_h.py with JiT-H/32 (patch 32 -> 16 x 16 image
# tokens, in-context class tokens from block 10) and the dropout of JiT training (https://github.com/LTH14/JiT, MIT
# License), plus the online code encoder. The context is the code context of the 256x256 version of the same image
# (16-pixel patches -> Haar transform over the 16 x 16 patch grid -> nearest code of each band's frozen codebook), so
# its 16 x 16 grid matches the 512 image tokens. Parameter names and shapes are those of pixellm.jit_h.JiTH.
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pixellm.jit_h import JiTH, modulate  # noqa: E402
from pixellm.model_util import RMSNorm  # noqa: E402

BASE_CONFIG = dict(input_size=512, patch_size=32, in_channels=3, hidden_size=1280, depth=32, num_heads=16, mlp_ratio=4.0,
                   bottleneck_dim=256, ctx_dim=768, codebook_size=16384, num_classes=1001, in_context_len=32,
                   in_context_start=10, ctx_level=None, ctx_patch_size=16, null_ctx=True)
# --mode imagenet: class-conditional (labels 0-999, 1001 = null label; row 1000 reserved, unused)
# --mode t2i: no class input; the null-label embedding stays as a constant bias, guidance on the codes
MODEL_CONFIGS = {'imagenet': dict(BASE_CONFIG, class_cond=True, null_label_bias=False),
                 't2i': dict(BASE_CONFIG, class_cond=False, null_label_bias=True)}
SAMPLING_CONFIGS = {
    'imagenet': dict(method='heun', steps=50, cfg=3.0, cfg_interval=[0.1, 1.0], t_eps=0.05, noise_scale=2.0, cfg_mode='class'),
    't2i': dict(method='heun', steps=50, cfg=3.0, cfg_interval=[0.1, 1.0], t_eps=0.05, noise_scale=2.0, cfg_mode='codes')}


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
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = rope(q)
        k = rope(k)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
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
    """one-level orthonormal 2D Haar transform over the token grid, fp32 (inverse: pixellm.jit_h.haar_idwt2d)"""
    n, t, d = x.shape
    h = w = int(t ** 0.5)
    x = x.float().reshape(n, h, w, d)
    a, b = x[:, 0::2, 0::2], x[:, 0::2, 1::2]
    c, e = x[:, 1::2, 0::2], x[:, 1::2, 1::2]
    bands = ((a + b + c + e) * 0.5, (a - b + c - e) * 0.5, (a + b - c - e) * 0.5, (a - b - c + e) * 0.5)
    return [band.reshape(n, -1, d) for band in bands]


class TrainJiTH512(JiTH):
    """JiT-H/32 with a code context, for training: JiT dropout (attention and MLP projections of the middle half of
    the blocks) and encode() from the clean 256x256 images to their codes"""
    def __init__(self, attn_drop=0.0, proj_drop=0.0, **config):
        super().__init__(**config)
        depth, hidden_size = len(self.blocks), self.pos_embed.shape[-1]
        num_heads = self.blocks[0].attn.num_heads
        mlp_ratio = config.get('mlp_ratio', 4.0)
        middle = lambda i: depth // 4 <= i < depth // 4 * 3  # noqa: E731
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio, attn_drop=attn_drop if middle(i) else 0.0,
                     proj_drop=proj_drop if middle(i) else 0.0)
            for i in range(depth)])
        self.ctx_patch_size = config.get('ctx_patch_size', 16)

    @torch.no_grad()
    def encode(self, img256, chunk=8192):
        """clean 256x256 images (N, 3, 256, 256) in [-1, 1] -> codes (N, 4, 64), fp32 throughout"""
        with torch.autocast('cuda', enabled=False):
            patches = F.unfold(img256.float(), self.ctx_patch_size, stride=self.ctx_patch_size).transpose(1, 2)
            codes = []
            for band, book in zip(haar_dwt2d(patches), self.codebooks()):
                book = book.float()
                e2 = book.pow(2).sum(-1)
                flat = band.reshape(-1, band.shape[-1])
                ids = torch.cat([torch.addmm(e2.unsqueeze(0), x, book.t(), beta=1.0, alpha=-2.0).argmin(dim=-1)
                                 for x in flat.split(chunk)])
                codes.append(ids.view(band.shape[0], -1))
        return torch.stack(codes, dim=1)
