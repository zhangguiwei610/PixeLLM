# Whole-prompt dropout for classifier-free guidance: during training, with probability TEXT_DROP_P (default 0.1) the
# user message (the class name) is replaced by empty text; the 256 code targets are kept. Loaded by ms-swift through
# --custom_register_path (train.py); it patches the template encoder.
from copy import deepcopy
import os
import random

from swift.template.base import Template
from swift.template.template_inputs import TemplateInputs

P = float(os.environ.get('TEXT_DROP_P', '0.1'))
assert 0 <= P <= 1
_encode = Template.encode


def encode(self, inputs, *args, **kwargs):
    if self.is_training and random.random() < P:
        inputs = deepcopy(inputs)
        if isinstance(inputs, dict):
            messages = inputs['messages']
        elif isinstance(inputs, TemplateInputs):
            messages = inputs.chosen.messages
        else:
            messages = inputs.messages
        for message in messages:
            if message['role'] == 'user':
                message['content'] = ''
    return _encode(self, inputs, *args, **kwargs)


Template.encode = encode
print(f'[pixellm] whole-prompt dropout p={P}; the unconditional prompt is an empty user message', flush=True)
