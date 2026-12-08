# PixeLLM-AR: class prompt -> 256 discrete image codes.
# The model is a Qwen3.5-architecture causal LM (transformers `qwen3_5`) whose vocabulary is extended by 4 x 16384 image
# code tokens <ll_i>, <lh_i>, <hl_i>, <hh_i>. An image is 64 raster positions (8 x 8) x 4 Haar bands; the sequence
# interleaves the bands per position: LL_0, LH_0, HL_0, HH_0, LL_1, ...
# Prompt: "<|im_start|>user\n{ImageNet class name}<|im_end|>\n<|im_start|>assistant\n", then the 256 code tokens; a
# text-to-image model takes the free text in place of the class name. The empty prompt is the unconditional input of
# classifier-free guidance.
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

IMAGE_START = 248320  # id of <ll_0>
CODES_PER_BAND = 16384
NUM_TOKENS = 256
TEMPLATE = '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n'
ASSETS = Path(__file__).resolve().parent.parent / 'assets'


def class_names():
    return json.loads((ASSETS / 'imagenet_class_names.json').read_text())['class_names']


def build_prompts(tokenizer):
    """token ids of the 1000 class prompts, of the empty prompt (second half of every batch) and the pad id"""
    prompts = [tokenizer(TEMPLATE.format(name), add_special_tokens=False)['input_ids'] for name in class_names()]
    empty = tokenizer(TEMPLATE.format(''), add_special_tokens=False)['input_ids']
    pad_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    assert tokenizer.convert_ids_to_tokens(IMAGE_START) == '<ll_0>'
    return prompts, empty, pad_id


def build_text_prompts(tokenizer, texts):
    """token ids of free-text prompts (text-to-image), of the empty prompt and the pad id"""
    prompts = [tokenizer(TEMPLATE.format(text), add_special_tokens=False)['input_ids'] for text in texts]
    empty = tokenizer(TEMPLATE.format(''), add_special_tokens=False)['input_ids']
    assert tokenizer.convert_ids_to_tokens(IMAGE_START) == '<ll_0>'
    return prompts, empty, tokenizer.convert_tokens_to_ids('<|im_end|>')


def load_ar(path, device='cuda'):
    """PixeLLM-AR in bf16 with sdpa attention. The linear-attention layers use the pure-PyTorch gated delta rule of
    transformers (the reference numbers were produced with it; the optional fla / causal-conv1d kernels are disabled)."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import transformers.models.qwen3_5.modeling_qwen3_5 as q35
    for name in ('causal_conv1d_fn', 'causal_conv1d_update', 'chunk_gated_delta_rule',
                 'fused_recurrent_gated_delta_rule', 'FusedRMSNormGated'):
        setattr(q35, name, None)
    model, info = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                              output_loading_info=True, local_files_only=True)
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        assert not info.get(key), (key, info.get(key))
    tokenizer = AutoTokenizer.from_pretrained(path)
    return model.to(device).eval(), tokenizer


class BandHead(torch.nn.Module):
    """output head that projects only onto the 16384 codes of the band of the current step (same weights)"""
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.calls = 0

    @property
    def weight(self):
        return self.original.weight

    def forward(self, hidden):
        lo = IMAGE_START + self.calls % 4 * CODES_PER_BAND
        self.calls += 1
        bias = getattr(self.original, 'bias', None)
        return F.linear(hidden, self.original.weight[lo:lo + CODES_PER_BAND],
                        None if bias is None else bias[lo:lo + CODES_PER_BAND])


class BandSampler(LogitsProcessor):
    """Samples one code per step from the band logits: guidance scale (1 = none), temperature, then min-p truncation
    (codes with probability < min_p x the most likely code are dropped). The batch is [class prompts; empty prompts];
    both halves receive the same sampled token."""
    def __init__(self, prompt_length, vocab_size, head, generator, *, cfg=1.0, temperature=1.0, min_p=0.02):
        self.prompt_length, self.vocab_size, self.head, self.generator = prompt_length, vocab_size, head, generator
        self.cfg, self.temperature, self.min_p = cfg, temperature, min_p

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_length
        assert 0 <= step < NUM_TOKENS and self.head.calls == step + 1 and scores.shape[-1] == CODES_PER_BAND
        lo = IMAGE_START + step % 4 * CODES_PER_BAND
        conditional, unconditional = scores.float().chunk(2)
        guided = (unconditional + self.cfg * (conditional - unconditional)) / self.temperature
        prob = guided.softmax(-1)
        prob = prob.masked_fill(prob < self.min_p * prob.max(-1, keepdim=True).values, 0.0)
        chosen = torch.multinomial(prob, 1, generator=self.generator) + lo
        result = torch.full((scores.shape[0], self.vocab_size), float('-inf'), device=scores.device, dtype=scores.dtype)
        return result.scatter_(1, chosen.repeat(2, 1), 0)


def batch_inputs(prompts, empty, labels, pad_id, device):
    rows = [prompts[int(y)] for y in labels] + [empty for _ in labels]
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):  # left padding
        ids[i, -len(row):] = torch.tensor(row, device=device)
        mask[i, -len(row):] = 1
    return ids, mask


@torch.inference_mode()
def sample_codes(model, prompts, empty, pad_id, labels, seed, *, cfg=1.0, temperature=1.0, min_p=0.02):
    """labels: class ids -> codes (len(labels), 4, 64) int64 (bands LL, LH, HL, HH; 8 x 8 raster order).
    One torch.Generator(seed) on the model's device drives the whole batch."""
    device = next(model.parameters()).device
    head = model.get_output_embeddings()
    if not isinstance(head, BandHead):
        head = BandHead(head)
        model.set_output_embeddings(head)
    ids, mask = batch_inputs(prompts, empty, labels, pad_id, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    head.calls = 0
    sampler = BandSampler(ids.shape[1], model.config.text_config.vocab_size, head, generator, cfg=cfg,
                          temperature=temperature, min_p=min_p)
    generation = GenerationConfig(do_sample=False, max_new_tokens=NUM_TOKENS, eos_token_id=None, pad_token_id=pad_id,
                                  use_cache=True, return_dict_in_generate=False)
    result = model.generate(input_ids=ids, attention_mask=mask, generation_config=generation,
                            logits_processor=LogitsProcessorList([sampler]), logits_to_keep=1)
    tokens = result[:len(labels), ids.shape[1]:]
    assert tokens.shape == (len(labels), NUM_TOKENS) and torch.equal(tokens, result[len(labels):, ids.shape[1]:])
    offsets = IMAGE_START + torch.arange(NUM_TOKENS, device=device) % 4 * CODES_PER_BAND
    codes = tokens - offsets
    assert codes.min() >= 0 and codes.max() < CODES_PER_BAND
    return codes.reshape(len(labels), 64, 4).permute(0, 2, 1).contiguous()
