import argparse
import os
from src.config import init_logging, set_seed
from src.eval.runner import run
from src.config import cuda_info

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tested_model_id', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct')
    parser.add_argument('--lora_adapter_id', type=str, default='')
    parser.add_argument('--mode', type=str, default='base')
    parser.add_argument('--max_samples', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='results')
    parser.add_argument('--hf_token', type=str, default='')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    init_logging()
    set_seed(args.seed)
    info = cuda_info()
    os.environ.setdefault('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
    run(
        tested_model_id=args.tested_model_id,
        mode=args.mode,
        lora_adapter_id=args.lora_adapter_id or None,
        hf_token=args.hf_token or None,
        max_samples=args.max_samples,
        seed=args.seed,
        out_dir=args.out_dir,
        offline=args.offline
    )

if __name__ == '__main__':
    main()