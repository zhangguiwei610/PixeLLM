# Code shards (encode_codes.py) -> ms-swift messages JSONL for class-conditional autoregression:
#   user: the ImageNet class name with its synonyms (assets/imagenet_class_names.json)
#   assistant: the 256 code tokens, per raster position p of the 8x8 band grid <ll_i><lh_i><hl_i><hh_i>
#   python train/ar/build_jsonl.py --codes /data/codes --split train --tencrop --out /data/jsonl/train.jsonl
#   python train/ar/build_jsonl.py --codes /data/codes --split val --out /data/jsonl/val.jsonl
import argparse
import glob
import json
import os
import re
from multiprocessing import Pool

import numpy as np

BANDS = ('ll', 'lh', 'hl', 'hh')
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets')
CLASS_NAMES = json.load(open(os.path.join(ASSETS, 'imagenet_class_names.json')))['class_names']
T = np.arange(256)
BAND, POS = T % 4, T // 4  # sequence step t = 4 p + b


def rows(path):
    a = np.load(path)
    labels = np.load(re.sub(r'(_tc\d+)?\.npy$', '_labels.npy', path))
    assert a.shape == (len(labels), 4, 64)
    out = []
    for codes, y in zip(a[:, BAND, POS], labels):
        image = ''.join(f'<{BANDS[b]}_{i}>' for b, i in zip(BAND, codes))
        out.append(json.dumps({'messages': [{'role': 'user', 'content': CLASS_NAMES[int(y)]},
                                            {'role': 'assistant', 'content': image}]}) + '\n')
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--tencrop', action='store_true', help='the 10 views <name>_tc{0..9}.npy of encode_codes.py --tencrop')
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=32)
    args = ap.parse_args()
    d = os.path.join(args.codes, args.split)
    if args.tencrop:
        files = sorted(glob.glob(os.path.join(d, '*_tc[0-9].npy')))
        assert files and len(files) % 10 == 0, len(files)
    else:
        files = sorted(f for f in glob.glob(os.path.join(d, '*.npy')) if not re.search(r'_(labels|tc\d+)\.npy$', f))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    with Pool(args.procs) as pool, open(args.out + '.tmp', 'w') as f:
        for text in pool.imap(rows, files):
            f.write(text)
            n += text.count('\n')
    os.rename(args.out + '.tmp', args.out)
    print(f'{args.out}: {n} rows from {len(files)} shards')


if __name__ == '__main__':
    main()
