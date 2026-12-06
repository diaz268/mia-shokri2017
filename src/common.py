"""Shared helpers (owner: Hadiya): seeds, paths, record format, the ONE split function."""
import os
import json
import random
import numpy as np
import torch

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def get_paths():
    if in_colab():
        root = "/content/drive/MyDrive/mia-shokri2017"
    else:
        root = os.environ.get(
            "MIA_DATA_ROOT",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "local_store"),
        )
    paths = {k: os.path.join(root, k) for k in ["data", "checkpoints", "results"]}
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def check_records(probs, labels, member):
    assert probs.ndim == 2, "probs must be (N, C)"
    N, C = probs.shape
    assert labels.shape == (N,) and member.shape == (N,), "labels/member must be (N,)"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3), "rows of probs must sum to 1"
    assert set(np.unique(member)).issubset({0, 1}), "member must be 0 or 1"
    assert labels.min() >= 0 and labels.max() < C, "labels must be in 0..C-1"


def save_records(path, probs, labels, member, meta=None):
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    member = np.asarray(member, dtype=np.int64)
    check_records(probs, labels, member)
    np.savez_compressed(path, probs=probs, labels=labels, member=member)
    if meta is not None:
        with open(path.replace(".npz", ".json"), "w") as f:
            json.dump(meta, f, indent=2)


def load_records(path):
    d = np.load(path, allow_pickle=False)
    check_records(d["probs"], d["labels"], d["member"])
    return {"probs": d["probs"], "labels": d["labels"], "member": d["member"]}


def check_disjoint(a, b, name_a="A", name_b="B"):
    overlap = np.intersect1d(a, b)
    assert len(overlap) == 0, f"{name_a} and {name_b} share {len(overlap)} indices!"


def make_splits(n_total, target_train, target_out, seed=SEED):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)
    t_tr = perm[:target_train]
    t_out = perm[target_train:target_train + target_out]
    shadow_pool = perm[target_train + target_out:]
    check_disjoint(t_tr, t_out, "target_train", "target_out")
    check_disjoint(t_tr, shadow_pool, "target_train", "shadow_pool")
    check_disjoint(t_out, shadow_pool, "target_out", "shadow_pool")
    return {"target_train": t_tr, "target_out": t_out, "shadow_pool": shadow_pool}


def make_shadow_split(shadow_pool, n_in, n_out, k, seed=SEED):
    assert n_in + n_out <= len(shadow_pool), "shadow pool too small for this in/out size"
    rng = np.random.RandomState(seed + 1000 + k)
    perm = rng.permutation(shadow_pool)
    s_in, s_out = perm[:n_in], perm[n_in:n_in + n_out]
    check_disjoint(s_in, s_out, f"shadow_in_{k}", f"shadow_out_{k}")
    return s_in, s_out