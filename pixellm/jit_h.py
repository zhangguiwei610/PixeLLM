# PixeLLM-JiT-H: pixel-space diffusion decoder that renders 256 discrete Haar-band codes into an image: JiT-H/16 at
# 256x256 (the released class-conditional decoder) or JiT-H/32 at 512x512 (class-conditional or, for text-to-image,
# without class), with the same codes and codebooks.
#
# The network follows JiT ("Back to Basics: Let Denoising Generative Models Denoise", Li & He, 2025;
# https://github.com/LTH14/JiT, MIT License, Copyright (c) 2025 Tianhong Li), which in turn references
# SiT (https://github.com/willisma/SiT) and LightningDiT (https://github.com/hustvl/LightningDiT).
# PixeLLM adds a code context: the 4 x 64 codes are looked up in 4 codebooks, inverse-Haar transformed into 256
# context tokens and fed to the network next to the noisy image tokens.
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_util import RMSNorm, VisionRotaryEmbeddingFast, rotate_half

HAAR_BANDS = ('LL', 'LH', 'HL', 'HH')


def haar_idwt2d(bands):
    """One-level inverse orthonormal 2D Haar transform over the token grid, in fp32.
    bands: 4 sub-bands (LL, LH, HL, HH), each (N, T/4, D), row-major -> (N, T, D)"""
    ll, lh, hl, hh = [band.float() for band in bands]
    n, t4, d = ll.shape
    h2 = w2 = int(t4 ** 0.5)
    ll, lh, hl, hh = [band.reshape(n, h2, w2, d) for band in (ll, lh, hl, hh)]
    x = ll.new_empty(n, 2 * h2, 2 * w2, d)
    x[:, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    x[:, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
    x[:, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
    x[:, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return x.reshape(n, 4 * t4, d)


def modulate(x, shift, scale):
    if shift.dim() == 2:
        shift, scale = shift.unsqueeze(1), scale.unsqueeze(1)
    return x * (1 + scale) + shift


class BottleneckPatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, pca_dim, embed_dim, bias=True):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        assert tuple(x.shape[-2:]) == self.img_size
        return self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)


class LabelEmbedder(nn.Module):
    """class labels -> vectors; index num_classes is the null label (unconditional branch of CFG)"""
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)

    def forward(self, labels):
        return self.embedding_table(labels)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size, bias=True), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
                          ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class _Rope(nn.Module):
    """2D RoPE with fixed cos / sin tables (non-persistent buffers)"""
    def __init__(self, cos, sin):
        super().__init__()
        self.register_buffer('freqs_cos', cos, persistent=False)
        self.register_buffer('freqs_sin', sin, persistent=False)

    def forward(self, t):
        return t * self.freqs_cos + rotate_half(t) * self.freqs_sin


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = rope(q)
        k = rope(k)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden_dim, bias=True):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    @torch.compile
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    @torch.compile
    def forward(self, x, c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.unsqueeze(1), gate_mlp.unsqueeze(1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Codebook(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.register_buffer('embed', torch.zeros(size, dim))


class JiTH(nn.Module):
    """JiT-H with a code context.
    forward(x, t, ctx, y): x (N, 3, H, W) noisy image, t (N,) time in [0, 1] (1 = clean), ctx (N, 256, 768) code context
    (codes_to_context), y (N,) class labels (num_classes = null label; None without class conditioning) -> predicted
    clean image (N, 3, H, W).
    The 256 context tokens always come from the 4 x 64 codes (16 x 16 grid of 16-pixel patches of the 256x256 image,
    ctx_patch_size); with patch_size 32 at 512x512 the image tokens form the same 16 x 16 grid.
    class_cond=False: no class input; c = t_emb (+ the null-label embedding if null_label_bias) + context embedding,
    and no in-context class tokens. null_ctx=True: a learned null context, the unconditional branch of CFG on the codes.
    ctx_level=None: no context-level embedding."""
    def __init__(self, input_size=256, patch_size=16, in_channels=3, hidden_size=1280, depth=32, num_heads=16,
                 mlp_ratio=4.0, bottleneck_dim=256, ctx_dim=768, codebook_size=16384, num_classes=1001,
                 in_context_len=32, in_context_start=4, ctx_level=0.0, ctx_patch_size=16, class_cond=True,
                 null_label_bias=False, null_ctx=False):
        super().__init__()
        assert ctx_patch_size * ctx_patch_size * in_channels == ctx_dim
        assert (input_size // patch_size) == 256 // ctx_patch_size, 'image tokens and context tokens share one grid'
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.ctx_level = ctx_level
        self.class_cond = class_cond
        self.null_label_bias = null_label_bias
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size)
        self.vq = nn.ModuleList([Codebook(codebook_size, ctx_dim) for _ in HAAR_BANDS])
        self.ctx_proj = nn.Linear(ctx_dim, hidden_size, bias=True)
        self.ctx_type_embed = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.ctx_cond_embedder = nn.Sequential(nn.Linear(ctx_dim, hidden_size, bias=True), nn.SiLU(),
                                               nn.Linear(hidden_size, hidden_size, bias=True))
        self.ctx_level_embedder = TimestepEmbedder(hidden_size) if ctx_level is not None else None
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, ctx_dim)) if null_ctx else None
        self.pos_embed = nn.Parameter(torch.zeros(1, self.x_embedder.num_patches, hidden_size), requires_grad=False)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.in_context_posemb = nn.Parameter(torch.zeros(1, in_context_len, hidden_size))
        grid = VisionRotaryEmbeddingFast(dim=hidden_size // num_heads // 2, pt_seq_len=input_size // patch_size)
        cos, sin = grid.freqs_cos.repeat(2, 1), grid.freqs_sin.repeat(2, 1)  # noisy tokens + context tokens
        d = cos.shape[-1]
        self.feat_rope = _Rope(cos, sin)
        self.feat_rope_incontext = _Rope(torch.cat([torch.ones(in_context_len, d), cos], 0),
                                         torch.cat([torch.zeros(in_context_len, d), sin], 0))
        self.blocks = nn.ModuleList([JiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

    def codebooks(self):
        return [vq.embed for vq in self.vq]

    def null_context(self, n):
        """the learned null context (N, 256, ctx_dim): unconditional branch of CFG on the codes"""
        return self.null_ctx.expand(n, self.x_embedder.num_patches, -1)

    def codes_to_context(self, codes):
        """codes (N, 4, 64) int, bands LL, LH, HL, HH, 8x8 raster order -> context (N, 256, 768) fp32"""
        books = [book.float() for book in self.codebooks()]
        return haar_idwt2d([F.embedding(codes[:, b], book) for b, book in enumerate(books)])

    def unpatchify(self, x, p):
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def forward(self, x, t, ctx, y=None):
        c = self.t_embedder(t)
        if self.class_cond:
            y_emb = self.y_embedder(y)
            c = c + y_emb
        elif self.null_label_bias:
            c = c + self.y_embedder(torch.full_like(t, self.num_classes, dtype=torch.long))
        if self.ctx_level_embedder is not None:
            s = torch.full_like(t, self.ctx_level)
            c = c + self.ctx_level_embedder(s * 1000)
        x = self.x_embedder(x)
        n = x.shape[1]
        c = c + self.ctx_cond_embedder(ctx.to(x.dtype).mean(dim=1))
        ctx_tokens = self.ctx_proj(ctx.to(x.dtype)) + self.pos_embed + self.ctx_type_embed
        x = torch.cat([x + self.pos_embed, ctx_tokens], dim=1)
        p = 0
        for i, block in enumerate(self.blocks):
            if self.class_cond and i == self.in_context_start:
                p = self.in_context_len
                x = torch.cat([y_emb.unsqueeze(1).repeat(1, p, 1) + self.in_context_posemb, x], dim=1)
            x = block(x, c, self.feat_rope if p == 0 else self.feat_rope_incontext)
        x = self.final_layer(x[:, p:p + n], c)
        return self.unpatchify(x, self.patch_size)


class Decoder(nn.Module):
    """JiT-H + its ODE sampler (Heun, class CFG inside a time interval). generate(ctx, labels, noise) -> images in
    [-1, 1]; t runs from 0 (noise) to 1 (image), z_t = t x + (1 - t) e."""
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.net = JiTH(**config['model'])
        s = config['sampling']
        self.img_size = config['model']['input_size']
        self.num_classes = config['model']['num_classes']
        self.t_eps = s['t_eps']
        self.noise_scale = s['noise_scale']
        self.method = s['method']
        self.steps = s['steps']
        self.cfg_scale = s['cfg']
        self.cfg_interval = tuple(s['cfg_interval'])
        self.cfg_mode = s.get('cfg_mode', 'class')  # 'class': null label; 'codes': null context, no class
        assert self.cfg_mode in ('class', 'codes')
        assert self.cfg_mode == 'class' or (self.net.null_ctx is not None and not self.net.class_cond)

    @torch.no_grad()
    def _forward_sample(self, z, t, ctx, labels):
        x_cond = self.net(z, t.flatten(), ctx, labels)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)
        if self.cfg_scale == 1.0:
            return v_cond
        if self.cfg_mode == 'class':
            x_uncond = self.net(z, t.flatten(), ctx, torch.full_like(labels, self.num_classes))
        else:
            x_uncond = self.net(z, t.flatten(), self.net.null_context(z.shape[0]), labels)
        v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)
        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)
        return v_uncond + cfg_scale_interval * (v_cond - v_uncond)

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, ctx, labels):
        return z + (t_next - t) * self._forward_sample(z, t, ctx, labels)

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, ctx, labels):
        v_pred_t = self._forward_sample(z, t, ctx, labels)
        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, ctx, labels)
        return z + (t_next - t) * (0.5 * (v_pred_t + v_pred_t_next))

    @torch.no_grad()
    def generate(self, ctx, labels, noise=None):
        """ctx (N, 256, 768) from net.codes_to_context, labels (N,) or None (no class), noise (N, 3, H, W) or None
        -> images (N, 3, H, W)"""
        bsz = ctx.shape[0]
        shape = (bsz, 3, self.img_size, self.img_size)
        if noise is not None and (tuple(noise.shape) != shape or noise.device != ctx.device):
            raise ValueError('noise must match the image shape and context device')
        z = self.noise_scale * (torch.randn(*shape, device=ctx.device) if noise is None else noise)
        ts = torch.linspace(0.0, 1.0, self.steps + 1, device=ctx.device).view(-1, 1, 1, 1, 1).expand(-1, bsz, -1, -1, -1)
        step = self._heun_step if self.method == 'heun' else self._euler_step
        for i in range(self.steps - 1):
            z = step(z, ts[i], ts[i + 1], ctx, labels)
        return self._euler_step(z, ts[-2], ts[-1], ctx, labels)

    @torch.no_grad()
    def decode(self, codes, labels=None, noise=None):
        """codes (N, 4, 64) int, labels (N,) or None (no class) -> images (N, 3, H, W) in [-1, 1] (bf16 autocast, as
        for all results)"""
        ctx = self.net.codes_to_context(codes)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.generate(ctx, labels, noise)


def load_decoder(weights_dir, device='cuda', *, cfg=None, steps=None):
    """weights_dir with config.json + model.safetensors (PixeLLM-JiT-H, or a 512 / text-to-image decoder exported by
    train/jit_h512/export.py)"""
    from safetensors.torch import load_file
    weights_dir = Path(weights_dir)
    config = json.loads((weights_dir / 'config.json').read_text())
    if cfg is not None:
        config['sampling']['cfg'] = cfg
    if steps is not None:
        config['sampling']['steps'] = steps
    decoder = Decoder(config)
    decoder.net.load_state_dict(load_file(str(weights_dir / 'model.safetensors')), strict=True)
    return decoder.to(device).eval()
