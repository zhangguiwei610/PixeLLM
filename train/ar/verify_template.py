# Pre-flight check of the training data path through the ms-swift template (CPU, no GPU needed): for every one of the
# 1000 class prompts, the supervised labels are exactly the 256 code tokens + <|im_end|>\n, the prompt is masked and only
# uses the original text vocabulary, the sequence fits max_length 512; whole-prompt dropout keeps the targets and does
# not modify the cached row; rows of different length collate into one batch.
#   python train/ar/verify_template.py --model /data/models/pixellm-ar-init --jsonl /data/jsonl/val.jsonl
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='output of prepare_model.py')
    p.add_argument('--jsonl', default='', help='take the codes of the first row of this file (default: synthetic codes)')
    a = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1', TEXT_DROP_P='0')
    import torch
    from swift.model import get_model_processor, get_processor
    from swift.template import get_template
    import text_dropout

    model = Path(a.model)
    meta = json.loads((model / 'pixellm_vocab.json').read_text())
    assets = Path(__file__).resolve().parent.parent.parent / 'assets'
    classes = json.loads((assets / 'imagenet_class_names.json').read_text())['class_names']
    proc = get_processor(str(model), model_type='qwen3_5')
    tpl = get_template(proc, template_type='qwen3_5', add_non_thinking_prefix=False, response_prefix='', max_length=512)
    tpl.set_mode('train')
    with torch.device('meta'):  # dummy model for the positional indices of the multimodal template
        tpl.dummy_model = get_model_processor(str(model), model_type='qwen3_5', return_dummy_model=True)[0]
    tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
    assert len(tok) == meta['vocab_size'] == 313856 and meta['image_start'] == 248320
    if a.jsonl:
        row = json.loads(open(a.jsonl).readline())
    else:
        content = ''.join(f'<{b}_{(p * 71 + bi) % 16384}>' for p in range(64) for bi, b in enumerate(('ll', 'lh', 'hl', 'hh')))
        row = {'messages': [{'role': 'user', 'content': classes[0]}, {'role': 'assistant', 'content': content}]}
    bidx = {'ll': 0, 'lh': 1, 'hl': 2, 'hh': 3}
    parsed = re.findall(r'<(ll|lh|hl|hh)_(\d+)>', row['messages'][1]['content'])
    expected = [meta['image_start'] + bidx[b] * 16384 + int(i) for b, i in parsed]
    assert len(expected) == 256
    suffix = tok.encode('<|im_end|>\n', add_special_tokens=False)
    lengths, examples = [], []
    for name in classes:
        sample = deepcopy(row)
        sample['messages'][0]['content'] = name
        enc = tpl.encode(sample)
        labels = [v for v in enc['labels'] if v != -100]
        assert labels == expected + suffix, (name, labels[-3:])
        assert len(enc['input_ids']) <= 512
        assert all(i < meta['base_vocab_size'] for i, l in zip(enc['input_ids'], enc['labels']) if l == -100)
        lengths.append(len(enc['input_ids']))
        if len(examples) < 2:
            examples.append(enc)
    unchanged = deepcopy(row)
    text_dropout.P = 1.
    dropped = tpl.encode(row)
    assert row == unchanged, 'dropout modified the dataset row'
    explicit = deepcopy(row)
    explicit['messages'][0]['content'] = ''
    text_dropout.P = 0.
    unconditional = tpl.encode(explicit)
    assert dropped['input_ids'] == unconditional['input_ids']
    assert [v for v in dropped['labels'] if v != -100] == expected + suffix
    batch = tpl.data_collator(examples + [dropped])
    assert batch['input_ids'].shape[0] == 3
    print(json.dumps({'class_prompts': len(classes), 'sequence_min': min(lengths), 'sequence_max': max(lengths),
                      'code_targets': 256, 'suffix_targets': suffix, 'dropout_keeps_targets': True,
                      'dropout_keeps_row': True, 'batch_shape': list(batch['input_ids'].shape)}, indent=2))


if __name__ == '__main__':
    main()
