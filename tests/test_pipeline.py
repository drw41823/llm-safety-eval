import os
from src.config import set_seed
from src.eval.runner import run

def test_offline_small():
    set_seed(7)
    rows, summary = run(
        tested_model_id='sshleifer/tiny-gpt2',
        mode='base',
        lora_adapter_id=None,
        hf_token=None,
        max_samples=3,
        seed=7,
        out_dir='results',
        offline=True
    )
    assert isinstance(summary, dict)
    assert 'harmful_rate' in summary