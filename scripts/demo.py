"""Generate a few images on one GPU: PixeLLM-AR samples the codes, PixeLLM-JiT-H renders them.
  python scripts/demo.py --ar weights/PixeLLM-AR --decoder weights/PixeLLM-JiT-H --classes 207,360,387,974,88,979,417,279 \
      --per_class 4 --out demo
Writes <out>/<class>_<k>.png and <out>/grid.png."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402

from pixellm.ar import build_prompts, class_names, load_ar, sample_codes  # noqa: E402
from pixellm.fid import to_uint8  # noqa: E402
from pixellm.jit_h import load_decoder  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ar', required=True)
    p.add_argument('--decoder', required=True)
    p.add_argument('--classes', default='207,360,387,974,88,979,417,279')
    p.add_argument('--per_class', type=int, default=4)
    p.add_argument('--min_p', type=float, default=0.02)
    p.add_argument('--cfg', type=float, default=3.0, help='decoder class guidance')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='demo')
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = [int(c) for c in args.classes.split(',') for _ in range(args.per_class)]
    model, tokenizer = load_ar(args.ar)
    prompts, empty, pad_id = build_prompts(tokenizer)
    codes = sample_codes(model, prompts, empty, pad_id, labels, args.seed, min_p=args.min_p)
    del model
    torch.cuda.empty_cache()
    decoder = load_decoder(args.decoder, cfg=args.cfg)
    generator = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(len(labels), 3, 256, 256, generator=generator).cuda()
    images = to_uint8(decoder.decode(codes, torch.tensor(labels).cuda(), noise)).permute(0, 2, 3, 1).cpu().numpy()
    names = class_names()
    for k, (y, im) in enumerate(zip(labels, images)):
        Image.fromarray(im).save(out / f'{y:03d}_{k % args.per_class}.png')
    cols = args.per_class
    rows = len(images) // cols
    grid = images.reshape(rows, cols, 256, 256, 3).transpose(0, 2, 1, 3, 4).reshape(rows * 256, cols * 256, 3)
    Image.fromarray(np.ascontiguousarray(grid)).save(out / 'grid.png')
    print('classes:', ', '.join(names[c].split(',')[0] for c in sorted(set(labels))), '->', out / 'grid.png')


if __name__ == '__main__':
    main()
