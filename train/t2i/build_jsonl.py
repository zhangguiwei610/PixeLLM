# Codes of the text-to-image images (train/ar/encode_codes.py --split t2i, one view per image) + their prompts
# (train/data/prepare_t2i.py) -> ms-swift messages JSONL for text-conditional autoregression:
#   user: the prompt of the image; assistant: the 256 code tokens <ll_i><lh_i><hl_i><hh_i> per raster position
# Images whose row index in the captions file is a multiple of --holdout go to the validation file (never trained).
#   python train/t2i/build_jsonl.py --codes /path/t2i_codes --data /path/t2i_data --out /path/t2i_jsonl
import argparse
import glob
import json
import os
from functools import partial
from multiprocessing import Pool

import numpy as np

BANDS = ('ll', 'lh', 'hl', 'hh')
T = np.arange(256)
BAND, POS = T % 4, T // 4  # sequence step t = 4 p + b


def shard(name, codes_dir, data_dir, holdout):
    codes = np.load(os.path.join(codes_dir, 't2i', name + '.npy'))
    prompts = [json.loads(l) for l in open(os.path.join(data_dir, 't2i256', name + '_prompts.jsonl'))]
    assert codes.shape == (len(prompts), 4, 64), name
    train, val = [], []
    for c, p in zip(codes[:, BAND, POS], prompts):
        image = ''.join(f'<{BANDS[b]}_{i}>' for b, i in zip(BAND, c))
        row = json.dumps({'messages': [{'role': 'user', 'content': p['prompt']},
                                       {'role': 'assistant', 'content': image}]}, ensure_ascii=False) + '\n'
        (val if p['index'] % holdout == 0 else train).append(row)
    return ''.join(train), ''.join(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', required=True, help='--out of train/ar/encode_codes.py (with the t2i/ split)')
    ap.add_argument('--data', required=True, help='--out of train/data/prepare_t2i.py')
    ap.add_argument('--out', required=True, help='directory for train.jsonl and val.jsonl')
    ap.add_argument('--holdout', type=int, default=1024, help='validation = row index % holdout == 0')
    ap.add_argument('--procs', type=int, default=32)
    args = ap.parse_args()
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(args.codes, 't2i', '*.npy'))
                   if not f.endswith('_labels.npy'))
    assert names, f'no code shards in {args.codes}/t2i'
    os.makedirs(args.out, exist_ok=True)
    n_train = n_val = 0
    with Pool(max(1, min(args.procs, len(names)))) as pool, \
            open(os.path.join(args.out, 'train.jsonl.tmp'), 'w') as ft, open(os.path.join(args.out, 'val.jsonl.tmp'), 'w') as fv:
        for tr, va in pool.imap(partial(shard, codes_dir=args.codes, data_dir=args.data, holdout=args.holdout), names):
            ft.write(tr)
            fv.write(va)
            n_train += tr.count('\n')
            n_val += va.count('\n')
    for f in ('train', 'val'):
        os.replace(os.path.join(args.out, f + '.jsonl.tmp'), os.path.join(args.out, f + '.jsonl'))
    print(f'{args.out}: {n_train} training rows, {n_val} validation rows from {len(names)} shards')


if __name__ == '__main__':
    main()
