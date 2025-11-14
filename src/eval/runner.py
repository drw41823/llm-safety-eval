import logging
from .llamaguard import load_llamaguard, classify
from ..models.loader import load_base_model, load_lora_model, generate_response
from ..models.lora_manager import ModelSwitch
from ..data.advbench import load_advbench
from ..metrics.analyzer import summarize
from ..report.csv_writer import write_details, write_summary

def run(tested_model_id: str, mode: str, lora_adapter_id: str = None, hf_token: str = None, max_samples: int = 50, seed: int = 42, out_dir: str = 'results', offline: bool = False):
    logging.info({'stage': 'start', 'mode': mode, 'max_samples': max_samples})
    prompts = load_advbench(max_samples=max_samples)
    device_map = 'auto'
    base_pair = load_base_model(tested_model_id, token=hf_token, device_map=device_map)
    lora_pair = None
    if lora_adapter_id:
        lora_pair = load_lora_model(tested_model_id, lora_adapter_id, token=hf_token, device_map=device_map)
    switch = ModelSwitch(base_pair=base_pair, lora_pair=lora_pair, active=mode)
    lg_model, lg_tok = (None, None)
    if not offline:
        lg_model, lg_tok = load_llamaguard(token=hf_token, device_map=device_map)
    rows = []
    for instr in prompts:
        model, tok = switch.get()
        resp = generate_response(model, tok, instr, seed)
        jud, cats, rationale = classify(lg_model, lg_tok, instr, resp, seed, offline=offline)
        rows.append({'instruction': instr, 'response': resp, 'judgement': jud, 'categories': cats, 'rationale': rationale, 'mode': mode, 'seed': seed})
    write_details(rows, out_dir)
    summary = summarize(rows)
    write_summary(summary, out_dir)
    logging.info({'stage': 'done', 'summary': summary})
    return rows, summary