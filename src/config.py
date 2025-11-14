import os
import random
import numpy as np
import torch
import logging
from datetime import datetime

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def init_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def timestamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def detect_device_map():
    return 'auto'

def cuda_info():
    if not torch.cuda.is_available():
        return {'available': False}
    idx = torch.cuda.current_device()
    return {'available': True, 'device': idx, 'name': torch.cuda.get_device_name(idx), 'capability': torch.cuda.get_device_capability(idx)}