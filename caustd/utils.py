import json, os, random
import numpy as np
import torch
import yaml

def X(p):
    return os.path.expandvars(os.path.expanduser(p))


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def out_dir(cfg, *parts):
    d = os.path.join(X(cfg['out_dir']), *parts)
    os.makedirs(d, exist_ok=True)
    return d


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
