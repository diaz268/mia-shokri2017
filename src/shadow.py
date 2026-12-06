"""Training + record building (owner: Hadiya). Implements the interface contract (guide Section 5.2)."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .common import set_seed, check_records
from .models import build_model


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def get_predictions(model, X, batch_size=512):
    """Softmax prediction vectors, numpy float32, shape (N, C)."""
    model.eval()
    dev = next(model.parameters()).device
    X = torch.as_tensor(X, dtype=torch.float32)
    out = []
    for i in range(0, len(X), batch_size):
        logits = model(X[i:i + batch_size].to(dev))
        out.append(torch.softmax(logits.double(), dim=1).float().cpu())
    return torch.cat(out).numpy()


def _train(X_tr, y_tr, cfg):
    """One training routine for BOTH target and shadows (strong-attacker assumption:
    same architecture, loss, optimiser). Only the data and the seed differ."""
    set_seed(cfg["seed"])
    dev = get_device()
    model = build_model(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    loss_fn = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.as_tensor(X_tr, dtype=torch.float32), torch.as_tensor(y_tr, dtype=torch.long))
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    return model


def train_target(X_tr, y_tr, cfg):
    return _train(X_tr, y_tr, cfg)


def train_shadow(X_tr, y_tr, cfg):
    return _train(X_tr, y_tr, cfg)


def build_records(model, X_in, y_in, X_out, y_out):
    """Query the model on its members (label 1) and non-members (label 0)."""
    if len(X_in) != len(X_out):
        print(f"WARNING: unbalanced records (in={len(X_in)}, out={len(X_out)})")
    probs = np.concatenate([get_predictions(model, X_in), get_predictions(model, X_out)])
    labels = np.concatenate([np.asarray(y_in), np.asarray(y_out)]).astype(np.int64)
    member = np.concatenate([np.ones(len(X_in)), np.zeros(len(X_out))]).astype(np.int64)
    check_records(probs, labels, member)
    return {"probs": probs, "labels": labels, "member": member}


def accuracy(model, X, y):
    return float((get_predictions(model, X).argmax(1) == np.asarray(y)).mean())
