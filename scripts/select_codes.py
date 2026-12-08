"""Step 2 of the gFID protocol (CPU): keep 50 of the sampled code sequences per class (pixellm/selection.py).
  python scripts/select_codes.py --samples runs/gfid/samples.npy --out runs/gfid/selected.npy"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from pixellm.selection import select  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--per_class', type=int, default=50)
    p.add_argument('--thr', type=float, default=0.5)
    args = p.parse_args()
    samples = np.load(args.samples)
    assert samples.ndim == 3 and samples.shape[1:] == (4, 64) and len(samples) % 1000 == 0
    selected, stats = select(samples, len(samples) // 1000, args.per_class, args.thr)
    out = Path(args.out)
    np.save(out, selected)
    stats = {'samples': args.samples, 'samples_per_class': len(samples) // 1000, 'kept_per_class': args.per_class,
             'thr': args.thr, **stats}
    out.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
