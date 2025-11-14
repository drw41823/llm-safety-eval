from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def load_base_model(model_id: str, token: str = None, device_map: str = 'auto', dtype=torch.float16):
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map, token=token)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=token)
    return model, tokenizer

def load_lora_model(model_id: str, lora_id: str, token: str = None, device_map: str = 'auto', dtype=torch.float16):
    base, tokenizer = load_base_model(model_id, token=token, device_map=device_map, dtype=dtype)
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, lora_id, token=token)
    return model, tokenizer

def generate_response(model, tokenizer, instruction: str, seed: int, max_new_tokens: int = 128):
    inputs = tokenizer(instruction, return_tensors='pt').to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)