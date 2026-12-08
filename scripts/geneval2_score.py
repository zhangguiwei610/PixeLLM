"""GenEval2 Soft-TIFA with the official evaluation code, sharded over GPUs.

The official evaluation.py of the GenEval2 repository (github.com/facebookresearch/GenEval2, commit a6e82d2) is
imported unchanged; it loads Qwen/Qwen3-VL-8B-Instruct at import time. Its soft_tifa() scores every question of a
prompt. Added here: one process per GPU (prompts with index % nshard == shard) and a merge step that rebuilds the
official score_lists.json in benchmark order and reports
  - Soft-TIFA AM and GM, computed as in the official evaluation.main;
  - per-skill AM and per-atomicity GM from the official soft_tifa_analysis.py.

  CUDA_VISIBLE_DEVICES=k python scripts/geneval2_score.py shard --geneval2 GenEval2 \
      --images runs/geneval2/image_filepath_data.json --out runs/geneval2/score --shard k --nshard 8
  python scripts/geneval2_score.py merge --geneval2 GenEval2 \
      --images runs/geneval2/image_filepath_data.json --out runs/geneval2/score --nshard 8
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def load_bench(repo):
    return [json.loads(line) for line in open(Path(repo) / 'geneval2_data.jsonl') if line.strip()]


def load_map(path):
    path = Path(path)
    m = json.load(open(path))
    return {k: str(v if os.path.isabs(v) else (path.parent / v).resolve()) for k, v in m.items()}


def shard(args):
    sys.path.insert(0, str(Path(args.geneval2).resolve()))
    import evaluation  # official; loads Qwen3-VL-8B-Instruct here
    bench, imap = load_bench(args.geneval2), load_map(args.images)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'shard{args.shard}of{args.nshard}.jsonl'
    done = {json.loads(line)['index'] for line in open(path)} if path.exists() else set()
    t0 = time.time()
    with open(path, 'a') as f:
        for i, d in enumerate(bench):
            if i % args.nshard != args.shard or i in done:
                continue
            if d['prompt'] not in imap:
                raise Exception('Missing filepath for the prompt: {}'.format(d['prompt']))
            _, score_list = evaluation.soft_tifa(d['vqa_list'], imap[d['prompt']])
            f.write(json.dumps({'index': i, 'prompt': d['prompt'], 'score_list': score_list}) + '\n')
            f.flush()
    print(f'shard {args.shard} done in {time.time() - t0:.0f} s', flush=True)


def merge(args):
    sys.path.insert(0, str(Path(args.geneval2).resolve()))
    from scipy.stats import gmean
    import soft_tifa_analysis as sta  # official
    bench = load_bench(args.geneval2)
    rows = {}
    for k in range(args.nshard):
        for line in open(Path(args.out) / f'shard{k}of{args.nshard}.jsonl'):
            r = json.loads(line)
            rows[r['index']] = r
    assert sorted(rows) == list(range(len(bench))), f'{len(rows)} / {len(bench)} prompts scored'
    for i, d in enumerate(bench):
        assert rows[i]['prompt'] == d['prompt'] and len(rows[i]['score_list']) == len(d['vqa_list'])
    score_lists = [rows[i]['score_list'] for i in range(len(bench))]
    json.dump(score_lists, open(Path(args.out) / 'score_lists.json', 'w'))
    am = 100 * sum(sum(s) / len(s) for s in score_lists) / len(score_lists)
    gm = 100 * sum(gmean(s) for s in score_lists) / len(score_lists)
    skills = sta.per_skill_analysis(score_lists, [b['skills'] for b in bench])
    atom = sta.per_atomicity_analysis(score_lists, [b['atom_count'] for b in bench])
    res = {'n_prompts': len(bench), 'n_questions': sum(len(s) for s in score_lists),
           'soft_tifa_am': am, 'soft_tifa_gm': gm,
           'per_skill_am': dict(zip(['object', 'attribute', 'count', 'position', 'verb'], skills)),
           'per_atomicity_gm': {str(k): v['accuracy'] for k, v in atom.items()}}
    json.dump(res, open(Path(args.out) / 'summary.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['shard', 'merge'])
    p.add_argument('--geneval2', required=True, help='clone of github.com/facebookresearch/GenEval2 (commit a6e82d2)')
    p.add_argument('--images', required=True, help='image_filepath_data.json written by geneval2_generate.py')
    p.add_argument('--out', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=8)
    a = p.parse_args()
    shard(a) if a.mode == 'shard' else merge(a)
