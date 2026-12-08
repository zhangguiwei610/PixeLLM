# ImageNet -> 256 x 256 center crops (ADM) in uint8 shards, the input format of the training scripts:
#   <out>/train256/<name>.npy  uint8 [N, 256, 256, 3]  +  <name>_labels.npy  int64 [N]
#   <out>/val256/<name>.npy    ...
# With --jpeg512 (input of the 512 decoder, train/jit_h512/): also the original encoded images of every shard, in the
# same order, <out>/<split>512jpg/<name>.jpgbin (concatenated bytes) + <name>_jpgoff.npy int64 [N + 1] (offsets); the
# 512 x 512 center crop is made from them at training time.
# Labels are the indices of the sorted WordNet ids (n01440764 = 0, ...), i.e. the order of
# assets/imagenet_class_names.json. Input is either the usual ILSVRC2012 folder layout <imagenet>/{train,val}/<wnid>/*.JPEG
# (validation images sorted into class folders) or, with --hf_parquet, the parquet files of the Hugging Face imagenet-1k
# dataset ({train,validation}-*.parquet, one output shard per file). Finished shards are skipped on restart.
#   python train/data/prepare_imagenet.py --imagenet /data/ILSVRC2012 --out /data/imagenet256
#   python train/data/prepare_imagenet.py --hf_parquet /data/imagenet-1k/data --out /data/imagenet256
import argparse
import glob
import io
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from PIL import Image

IMAGE_SIZE = 256
EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')


def center_crop_arr(pil_image, image_size):
    """center crop of ADM (github.com/openai/guided-diffusion, image_datasets.py), as used by JiT"""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


def load(src):
    """file path or encoded bytes -> uint8 [256, 256, 3]"""
    with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as im:
        return np.asarray(center_crop_arr(im.convert('RGB'), IMAGE_SIZE))


def folder_shards(root, split, shard_size):
    """[(name, [(path, label)])] in ImageFolder order: sorted class folders, sorted files"""
    classes = sorted(e.name for e in os.scandir(os.path.join(root, split)) if e.is_dir())
    assert len(classes) == 1000, f'{root}/{split}: {len(classes)} class folders'
    items = []
    for label, wnid in enumerate(classes):
        d = os.path.join(root, split, wnid)
        items += [(os.path.join(d, f), label) for f in sorted(os.listdir(d)) if f.lower().endswith(EXTENSIONS)]
    return [(f'{split}-{k // shard_size:05d}', items[k:k + shard_size]) for k in range(0, len(items), shard_size)]


def parquet_shards(root, split):
    files = sorted(glob.glob(os.path.join(root, f'{"validation" if split == "val" else split}-*.parquet')))
    assert files, f'no {split} parquet files in {root}'
    return [(os.path.basename(f)[:-len('.parquet')], f) for f in files]


def write_jpeg(items, base):
    """original encoded images of a shard -> <base>.jpgbin + <base>_jpgoff.npy"""
    blobs = [s if isinstance(s, bytes) else open(s, 'rb').read() for s, _ in items]
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64)
    with open(base + '.jpgbin.tmp', 'wb') as f:
        for b in blobs:
            f.write(b)
    os.replace(base + '.jpgbin.tmp', base + '.jpgbin')
    np.save(base + '_jpgoff.tmp.npy', offsets)
    os.replace(base + '_jpgoff.tmp.npy', base + '_jpgoff.npy')


def write_shard(job, dst, dst_jpeg=None):
    name, src = job
    base = os.path.join(dst, name)
    jpeg_done = dst_jpeg is None or os.path.exists(os.path.join(dst_jpeg, name + '_jpgoff.npy'))
    if os.path.exists(base + '_labels.npy') and jpeg_done:  # written last
        return name, 0
    if isinstance(src, str):  # parquet file
        import pyarrow.parquet as pq
        table = pq.read_table(src, columns=['image', 'label'])
        items = [(im['bytes'], y) for im, y in zip(table.column('image').to_pylist(), table.column('label').to_pylist())]
    else:
        items = src
    if not jpeg_done:
        write_jpeg(items, os.path.join(dst_jpeg, name))
    if os.path.exists(base + '_labels.npy'):
        return name, 0
    images = np.stack([load(s) for s, _ in items])
    labels = np.array([y for _, y in items], dtype=np.int64)
    assert labels.min() >= 0 and labels.max() < 1000
    np.save(base + '.tmp.npy', images)
    os.replace(base + '.tmp.npy', base + '.npy')
    np.save(base + '_labels.tmp.npy', labels)
    os.replace(base + '_labels.tmp.npy', base + '_labels.npy')
    return name, len(images)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--imagenet', help='root of the ILSVRC2012 folder layout')
    src.add_argument('--hf_parquet', help='directory of the Hugging Face imagenet-1k parquet files')
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--shard_size', type=int, default=5000, help='images per shard (folder input)')
    ap.add_argument('--max_shards', type=int, default=0, help='only the first shards of each split (smoke tests)')
    ap.add_argument('--procs', type=int, default=32)
    ap.add_argument('--jpeg512', action='store_true', help='also keep the original images for the 512 decoder')
    args = ap.parse_args()
    for split in args.splits.split(','):
        jobs = (parquet_shards(args.hf_parquet, split) if args.hf_parquet else
                folder_shards(args.imagenet, split, args.shard_size))
        if args.max_shards:
            jobs = jobs[:args.max_shards]
        dst = os.path.join(args.out, f'{split}256')
        os.makedirs(dst, exist_ok=True)
        dst_jpeg = os.path.join(args.out, f'{split}512jpg') if args.jpeg512 else None
        if dst_jpeg:
            os.makedirs(dst_jpeg, exist_ok=True)
        n = 0
        with Pool(min(args.procs, len(jobs))) as pool:
            for name, k in pool.imap_unordered(partial(write_shard, dst=dst, dst_jpeg=dst_jpeg), jobs):
                n += k
                print(f'{split}/{name}: {k} images', flush=True)
        print(f'{dst}: {len(jobs)} shards, {n} new images', flush=True)


if __name__ == '__main__':
    main()
