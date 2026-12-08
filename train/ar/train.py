# Training of PixeLLM-AR with megatron-swift (`megatron sft` of ms-swift): full training of the language model
# of prepare_model.py's model on the JSONL of build_jsonl.py; 10 epochs, global batch 512, cosine LR 1e-4 -> 1e-5,
# full-vocabulary cross entropy on the 256 code tokens and the closing <|im_end|>\n (the prompt is masked), 10 %
# whole-prompt dropout for CFG (text_dropout.py). The vision tower and its aligner are frozen.
# Run the launcher once per node; ms-swift starts torchrun from NPROC_PER_NODE / NNODES / NODE_RANK / MASTER_ADDR /
# MASTER_PORT. The global batch is fixed at 512, so gradient accumulation = 512 / (micro batch x number of GPUs).
#   python train/ar/train.py --model /data/models/pixellm-ar-init --train /data/jsonl/train.jsonl \
#       --val /data/jsonl/val.jsonl --output_dir runs/ar --nnodes 2 --node_rank 0 --master_addr <node 0>
#   python train/ar/train.py ... --dry_run      # print the command and environment
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
GLOBAL_BATCH = 512


def command(a):
    return [a.megatron, 'sft',
        '--model', a.model, '--model_type', 'qwen3_5',
        '--torch_dtype', 'bfloat16', '--template', 'qwen3_5',
        '--add_non_thinking_prefix', 'false', '--response_prefix', '',
        '--custom_register_path', str(HERE / 'fix_dist_ckpt_validate.py'), str(HERE / 'text_dropout.py'),
        '--tuner_type', 'full', '--freeze_llm', 'false', '--freeze_vit', 'true', '--freeze_aligner', 'true',
        '--vit_attn_impl', 'sdpa', '--dataset', a.train,
        '--val_dataset', a.val, '--split_dataset_ratio', '0',
        '--lazy_tokenize', 'true', '--dataset_num_proc', '32', '--dataloader_num_workers', '4',
        '--max_length', '512', '--truncation_strategy', 'delete', '--packing', 'false', '--padding_free', 'false',
        '--tensor_model_parallel_size', '1', '--pipeline_model_parallel_size', '1', '--context_parallel_size', '1',
        '--micro_batch_size', str(a.micro_batch_size), '--global_batch_size', str(GLOBAL_BATCH),
        '--attention_backend', 'unfused',
        '--cross_entropy_loss_fusion', 'true', '--recompute_granularity', 'none',
        '--num_train_epochs', '10', '--lr', '1e-4', '--min_lr', '1e-5', '--lr_decay_style', 'cosine',
        '--lr_warmup_iters', '500', '--optimizer', 'adam', '--adam_beta1', '0.9', '--adam_beta2', '0.95',
        '--adam_eps', '1e-8', '--weight_decay', '0.05', '--clip_grad', '1.0',
        '--use_distributed_optimizer', 'true', '--overlap_grad_reduce', 'true', '--overlap_param_gather', 'true',
        '--eval_steps', '2500', '--eval_iters', '20', '--save_steps', str(a.save_steps),
        '--save_total_limit', str(a.save_total_limit),
        '--save_safetensors', 'false', '--logging_steps', '10', '--seed', '42',
        '--add_version', 'false', '--output_dir', a.output_dir] + a.extra


def environment(a):
    return dict(os.environ, NPROC_PER_NODE=str(a.nproc_per_node), NNODES=str(a.nnodes), NODE_RANK=str(a.node_rank),
        MASTER_ADDR=a.master_addr, MASTER_PORT=str(a.master_port), TEXT_DROP_P='0.1',
        HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', CUDA_DEVICE_MAX_CONNECTIONS='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TORCH_NCCL_ASYNC_ERROR_HANDLING='1',
        OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
        TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='0', NVIDIA_TF32_OVERRIDE='0',
        HF_DATASETS_CACHE=os.path.join(a.output_dir, 'cache', 'datasets'),
        PYTHONPATH=os.pathsep.join(p for p in (str(HERE), os.environ.get('PYTHONPATH', '')) if p))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='output of prepare_model.py')
    p.add_argument('--train', required=True, help='training JSONL (build_jsonl.py --tencrop)')
    p.add_argument('--val', required=True, help='validation JSONL')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--nproc_per_node', type=int, default=8)
    p.add_argument('--nnodes', type=int, default=1)
    p.add_argument('--node_rank', type=int, default=0)
    p.add_argument('--master_addr', default='127.0.0.1')
    p.add_argument('--master_port', type=int, default=29500)
    p.add_argument('--micro_batch_size', type=int, default=32)
    p.add_argument('--save_steps', type=int, default=5000)
    p.add_argument('--save_total_limit', type=int, default=4)
    p.add_argument('--megatron', default='megatron', help='the megatron CLI of ms-swift')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('extra', nargs='*', help='further `megatron sft` arguments (after --)')
    a = p.parse_args()
    world = a.nproc_per_node * a.nnodes
    assert GLOBAL_BATCH % (a.micro_batch_size * world) == 0, 'global batch 512 must be a multiple of micro batch x GPUs'
    cmd, env = command(a), environment(a)
    if a.dry_run:
        keys = ('NPROC_PER_NODE', 'NNODES', 'NODE_RANK', 'MASTER_ADDR', 'MASTER_PORT', 'TEXT_DROP_P')
        print(json.dumps({'argv': cmd, 'env': {k: env[k] for k in keys},
                          'gradient_accumulation': GLOBAL_BATCH // (a.micro_batch_size * world)}, indent=2))
        return
    os.makedirs(a.output_dir, exist_ok=True)
    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == '__main__':
    main()
