import os, random
import numpy as np
import torch

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_records(path, rec):
    """rec = {'probs': (N,C), 'labels': (N,), 'member': (N,)}"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, probs=rec["probs"], labels=rec["labels"], member=rec["member"])

def load_records(path):
    d = np.load(path)
    return {"probs": d["probs"], "labels": d["labels"], "member": d["member"]}

def split_pools(n_total, target_size, seed=SEED):
    """ONE split used by everybody: returns disjoint target and shadow index arrays."""
    idx = np.random.RandomState(seed).permutation(n_total)
    return idx[:target_size], idx[target_size:]

def check_disjoint(a, b, name="sets"):
    overlap = np.intersect1d(a, b)
    assert len(overlap) == 0, f"LEAK: {len(overlap)} shared indices in {name}"