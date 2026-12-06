"""Per-class attack models (owner: Hadiya).
One binary classifier per output class: input = prediction vector, output = member (1) / non-member (0)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def _new_attack_model(seed):
    # Same model type for every class (guide, Phase 3).
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=seed)


def train_attack(shadow_records, C, seed=0):
    """shadow_records: dict {probs (N,C), labels (N,), member (N,)}  -> {class_id: model}"""
    probs, labels, member = (shadow_records[k] for k in ("probs", "labels", "member"))
    models = {}
    for c in range(C):
        idx = labels == c
        y = member[idx]
        if idx.sum() < 10 or len(np.unique(y)) < 2:
            models[c] = None          # too little data: fall back to a constant guess later
            continue
        m = _new_attack_model(seed)
        m.fit(probs[idx], y)
        models[c] = m
    return models


def train_attack_single(shadow_records, seed=0):
    """Phase 2 baseline: ONE attack model for all classes (true label is not used)."""
    m = _new_attack_model(seed)
    m.fit(shadow_records["probs"], shadow_records["member"])
    return m


def predict_membership(attack_models, records):
    """Return 0/1 predictions (N,) using the attack model of each record's true class."""
    probs, labels = records["probs"], records["labels"]
    pred = np.zeros(len(labels), dtype=np.int64)
    for c, m in attack_models.items():
        idx = labels == c
        if idx.sum() == 0:
            continue
        pred[idx] = 1 if m is None else m.predict(probs[idx])
    return pred
