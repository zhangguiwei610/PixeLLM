# Qwen3.5-4B (Hugging Face Qwen/Qwen3.5-4B, revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) -> the initial PixeLLM-AR
# model: the vocabulary is extended by the 4 x 16384 image-code tokens.
#   [0, 248320)                   original Qwen rows (the tokenizer is padded with <haar_reserved_i> up to 248320)
#   [248320 + 16384 b + i]        <ll_i> / <lh_i> / <hl_i> / <hh_i> (band b = LL, LH, HL, HH)
#   [313856 - 512, 313856)        <haar_unused_i>, padding to a multiple of 128
# The original rows are kept bit-exact (tied embeddings: also the output head); the new rows are the mean of the original
# rows + 0.1 x their per-dimension std x N(0, 1) noise (seed 0). All other tensors are copied unchanged.
#   hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir /data/models/Qwen3.5-4B
#   python train/ar/prepare_model.py --base /data/models/Qwen3.5-4B --out /data/models/pixellm-ar-init
import argparse
import hashlib
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

BANDS = ('ll', 'lh', 'hl', 'hh')
CODES_PER_BAND = 16384
EMBED = 'model.language_model.embed_tokens.weight'
# SHA-256 of the bf16 bytes of the original rows and of the new rows, for the revision above
EXPECTED = {'base_embedding_sha256': '2a68153b498532801ab605bb03fe617c57b3e6a3ba019301fb70ada0c864a2f7',
            'fresh_rows_sha256': 'abbb33337eedf6cc6e31588f2f7164e0ed1cb26952b811611a1de1d902b65bb5'}


def sha256(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='local copy of Qwen/Qwen3.5-4B')
    ap.add_argument('--out', required=True)
    ap.add_argument('--noise', type=float, default=0.1, help='noise std of the new rows, relative to the per-dim std')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_check', action='store_true', help='do not compare the embedding hashes with EXPECTED')
    args = ap.parse_args()
    from transformers import AddedToken, AutoTokenizer

    assert not os.path.exists(args.out), args.out
    tmp = args.out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(args.base, tmp, ignore=shutil.ignore_patterns('*.safetensors', '.cache', '.git*'))
    cfg = json.load(open(os.path.join(args.base, 'config.json')))
    base = cfg['text_config']['vocab_size']
    assert base == 248320, base

    tok = AutoTokenizer.from_pretrained(args.base)
    assert len(tok) <= base
    tok.add_tokens([f'<haar_reserved_{i}>' for i in range(len(tok), base)])
    codes = [f'<{b}_{i}>' for b in BANDS for i in range(CODES_PER_BAND)]
    tok.add_tokens([AddedToken(t, normalized=False, special=False) for t in codes])
    vocab = -(-len(tok) // 128) * 128
    tok.add_tokens([f'<haar_unused_{i}>' for i in range(len(tok), vocab)])
    assert len(tok) == vocab == 313856, len(tok)
    assert tok.convert_tokens_to_ids(codes) == list(range(base, base + len(codes)))
    tok.save_pretrained(tmp)
    tc_path = os.path.join(tmp, 'tokenizer_config.json')
    tc = json.load(open(tc_path))
    for k in ('is_local', 'local_files_only'):  # loading details recorded by save_pretrained
        tc.pop(k, None)
    json.dump(tc, open(tc_path, 'w'), indent=2, ensure_ascii=False)

    index = json.load(open(os.path.join(args.base, 'model.safetensors.index.json')))
    hashes = {}
    for shard in sorted(set(index['weight_map'].values())):
        sd = load_file(os.path.join(args.base, shard))
        if EMBED in sd:
            old = sd[EMBED]
            assert old.shape[0] == base, old.shape
            o = old.float()
            g = torch.Generator().manual_seed(args.seed)
            new = o.mean(0) + torch.randn(vocab - base, o.shape[1], generator=g) * o.std(0) * args.noise
            sd[EMBED] = torch.cat([old, new.to(old.dtype)])
            assert torch.equal(sd[EMBED][:base], old)
            hashes = {'base_embedding_sha256': sha256(old), 'fresh_rows_sha256': sha256(sd[EMBED][base:])}
            added = (vocab - base) * old.shape[1] * old.element_size()
        save_file(sd, os.path.join(tmp, shard), metadata={'format': 'pt'})
        del sd
    if not args.no_check:
        assert hashes == EXPECTED, f'embedding differs from the reference initialization: {hashes}'
    index['metadata'] = {**index.get('metadata', {}), 'total_size': index.get('metadata', {}).get('total_size', 0) + added}
    json.dump(index, open(os.path.join(tmp, 'model.safetensors.index.json'), 'w'), indent=2)

    cfg['text_config']['vocab_size'] = vocab
    json.dump(cfg, open(os.path.join(tmp, 'config.json'), 'w'), indent=2)
    meta = {'base_vocab_size': base, 'image_start': base, 'codes_per_band': CODES_PER_BAND, 'bands': BANDS,
            'tokens_per_band': 64, 'vocab_size': vocab, 'token_layout': 'band_contiguous',
            'sequence': 'user: ImageNet class name; assistant: 64 positions x <ll_i><lh_i><hl_i><hh_i>',
            'new_row_init': f'mean + {args.noise} * std * N(0, 1), seed {args.seed}', **hashes}
    json.dump(meta, open(os.path.join(tmp, 'pixellm_vocab.json'), 'w'), indent=2)
    os.rename(tmp, args.out)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
