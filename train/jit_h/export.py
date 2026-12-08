"""Training checkpoint -> PixeLLM-JiT-H directory (config.json + model.safetensors), loadable by
pixellm.jit_h.load_decoder and usable as --decoder of scripts/demo.py and scripts/decode_fid.py.
  python train/jit_h/export.py --ckpt runs/jit_h/train/checkpoint-last.pth --ema 2 --out runs/jit_h/export"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import SAMPLING_CONFIG  # noqa: E402
from pixellm.jit_h import Decoder  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--ema', default=2, type=int, choices=[0, 1, 2], help='0: live weights, 1/2: --ema_decay1/2')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    from safetensors.torch import save_file
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    state = ckpt[{0: 'model', 1: 'ema1', 2: 'ema2'}[args.ema]]
    config = {'architecture': 'PixeLLM-JiT-H/16', 'model': ckpt['config'], 'sampling': SAMPLING_CONFIG}
    state = {k: v.float().contiguous() for k, v in state.items()}
    Decoder(config).net.load_state_dict(state, strict=True)  # same keys and shapes as the inference network

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / 'model.safetensors'), metadata={'format': 'pt'})
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    print(f'{out}: {len(state)} tensors, epoch {ckpt["epoch"]}, weights {["live", "ema1", "ema2"][args.ema]}')


if __name__ == '__main__':
    main()
