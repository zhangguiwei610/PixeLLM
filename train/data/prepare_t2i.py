# (image, prompt) pairs -> the input format of the text-to-image trainings (train/t2i/, train/jit_h512/ --mode t2i):
#   <out>/t2i256/<name>.npy           uint8 [N, 256, 256, 3]  center crops (ADM), the images of the 256 codes
#   <out>/t2i256/<name>_labels.npy    int64 [N] = -1 (no class)
#   <out>/t2i256/<name>_prompts.jsonl {"index": <row of the pair in the captions file>, "prompt": ...} per image
#   <out>/t2i512jpg/<name>.jpgbin + <name>_jpgoff.npy   512 x 512 center crops as JPEG (quality 95), same order
# Input: a JSONL file with one {"image": <path>, "prompt": <text>} per line; relative image paths are relative to
# --image_root. Finished shards are skipped on restart.
#   python train/data/prepare_t2i.py --captions /path/data/captions.jsonl --image_root /path/data --out /path/t2i_data
import argparse
import io
import json
import os
from functools import partial
from multiprocessing import Pool
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_imagenet import center_crop_arr  # noqa: E402


def write_shard(job, out, image_root, quality):
    name, rows = job
    d256, d512 = os.path.join(out, 't2i256'), os.path.join(out, 't2i512jpg')
    base = os.path.join(d256, name)
    if os.path.exists(base + '_labels.npy'):  # written last
        return name, 0
    images, blobs = [], []
    for _, rec in rows:
        path = rec['image'] if os.path.isabs(rec['image']) else os.path.join(image_root, rec['image'])
        with Image.open(path) as im:
            im = im.convert('RGB')
            images.append(np.asarray(center_crop_arr(im, 256)))
            buf = io.BytesIO()
            center_crop_arr(im, 512).save(buf, format='JPEG', quality=quality)
            blobs.append(buf.getvalue())
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64)
    with open(os.path.join(d512, name + '.jpgbin.tmp'), 'wb') as f:
        for b in blobs:
            f.write(b)
    os.replace(os.path.join(d512, name + '.jpgbin.tmp'), os.path.join(d512, name + '.jpgbin'))
    np.save(os.path.join(d512, name + '_jpgoff.tmp.npy'), offsets)
    os.replace(os.path.join(d512, name + '_jpgoff.tmp.npy'), os.path.join(d512, name + '_jpgoff.npy'))
    with open(base + '_prompts.jsonl', 'w') as f:
        for i, rec in rows:
            f.write(json.dumps({'index': i, 'prompt': rec['prompt']}, ensure_ascii=False) + '\n')
    np.save(base + '.tmp.npy', np.stack(images))
    os.replace(base + '.tmp.npy', base + '.npy')
    np.save(base + '_labels.tmp.npy', np.full(len(rows), -1, dtype=np.int64))
    os.replace(base + '_labels.tmp.npy', base + '_labels.npy')
    return name, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--captions', required=True, help='JSONL: {"image": <path>, "prompt": <text>} per line')
    ap.add_argument('--image_root', default='', help='base directory of relative image paths')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard_size', type=int, default=5000)
    ap.add_argument('--quality', type=int, default=95, help='JPEG quality of the 512 crops')
    ap.add_argument('--max_shards', type=int, default=0, help='only the first shards (smoke tests)')
    ap.add_argument('--procs', type=int, default=32)
    args = ap.parse_args()
    rows = []
    with open(args.captions) as f:
        for i, line in enumerate(f):
            if line.strip():
                rec = json.loads(line)
                assert rec.get('image') and isinstance(rec.get('prompt'), str), f'line {i + 1}: need "image" and "prompt"'
                rows.append((i, rec))
    jobs = [(f't2i-{k // args.shard_size:05d}', rows[k:k + args.shard_size]) for k in range(0, len(rows), args.shard_size)]
    if args.max_shards:
        jobs = jobs[:args.max_shards]
    for d in ('t2i256', 't2i512jpg'):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    n = 0
    with Pool(max(1, min(args.procs, len(jobs)))) as pool:
        for name, k in pool.imap_unordered(partial(write_shard, out=args.out, image_root=args.image_root,
                                                   quality=args.quality), jobs):
            n += k
            print(f'{name}: {k} images', flush=True)
    print(f'{args.out}: {len(jobs)} shards, {n} new images', flush=True)


if __name__ == '__main__':
    main()
