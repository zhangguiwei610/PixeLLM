"""Initial checkpoint for training PixeLLM-JiT-H: the official JiT-H/16 ImageNet 256x256 weights plus the
code-context modules, with the 4 codebooks taken from the released PixeLLM-JiT-H weights or from train/codebook/
(frozen during training).
  python train/jit_h/init_from_official.py --official <JiT-H-16 checkpoint-last.pth> \
      --codebooks weights/PixeLLM-JiT-H/model.safetensors --out runs/jit_h/init.pth
- JiT weights: every tensor of the official network (--weights selects the live weights or one of its EMAs).
- Class table: 1002 rows. Rows 0-999 are the ImageNet classes, row 1001 is the null label of classifier-free guidance;
  row 1000 is reserved, unused. Rows 1000 and 1001 start from the official null row.
- New modules (context projection, context type embedding, context adaLN MLP, level embedding) are initialized as in
  JiT; the last layers of the context adaLN MLP and of the level embedding start at zero."""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import MODEL_CONFIG, TrainJiTH  # noqa: E402


def init_new_modules_(net):
    """JiT initialization of the modules that the official checkpoint does not have"""
    nn.init.xavier_uniform_(net.ctx_proj.weight)
    nn.init.zeros_(net.ctx_proj.bias)
    nn.init.normal_(net.ctx_type_embed, std=0.02)
    for mlp in (net.ctx_cond_embedder, net.ctx_level_embedder.mlp):
        nn.init.normal_(mlp[0].weight, std=0.02)
        nn.init.zeros_(mlp[0].bias)
        nn.init.zeros_(mlp[2].weight)
        nn.init.zeros_(mlp[2].bias)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--official', required=True, help='official JiT-H/16 (256x256) checkpoint-last.pth')
    parser.add_argument('--weights', default='model', choices=['model', 'model_ema1', 'model_ema2'],
                        help='which weights of the official checkpoint to start from')
    parser.add_argument('--codebooks', required=True, help='PixeLLM-JiT-H model.safetensors (vq.{0..3}.embed) or a codebook file of '
                        'train/codebook/export.py (LL, LH, HL, HH)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', default=0, type=int)
    args = parser.parse_args()

    from safetensors import safe_open
    with torch.serialization.safe_globals([argparse.Namespace]):
        official = torch.load(args.official, map_location='cpu', weights_only=True, mmap=True)[args.weights]
    official = {k[len('net.'):]: v for k, v in official.items() if k.startswith('net.') and 'rope' not in k}

    torch.manual_seed(args.seed)
    net = TrainJiTH(**MODEL_CONFIG)
    init_new_modules_(net)
    state = net.state_dict()
    new_prefixes = ('ctx_proj.', 'ctx_type_embed', 'ctx_cond_embedder.', 'ctx_level_embedder.', 'vq.')
    expected = {k for k in state if not k.startswith(new_prefixes)}
    assert set(official) == expected, ('official keys differ', sorted(set(official) ^ expected)[:10])

    table = 'y_embedder.embedding_table.weight'
    null = official[table][1000:1001]
    assert official[table].shape[0] == 1001
    official[table] = torch.cat([official[table], null], 0)  # row 1000 (reserved) = row 1001 (null) = official null
    for k, v in official.items():
        assert state[k].shape == v.shape, (k, state[k].shape, v.shape)
        state[k] = v.float()
    with safe_open(args.codebooks, 'pt') as f:
        bands = ('LL', 'LH', 'HL', 'HH')
        names = bands if set(bands) <= set(f.keys()) else [f'vq.{b}.embed' for b in range(4)]
        for b, name in enumerate(names):
            book = f.get_tensor(name)
            assert book.shape == state[f'vq.{b}.embed'].shape
            state[f'vq.{b}.embed'] = book.float()
    net.load_state_dict(state, strict=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': net.state_dict(), 'config': MODEL_CONFIG}, args.out)
    print(f'{args.out}: {len(state)} tensors, {sum(v.numel() for v in state.values()) / 1e6:.1f} M values')


if __name__ == '__main__':
    main()
