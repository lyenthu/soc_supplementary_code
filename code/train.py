# -*- coding: utf-8 -*-
"""Shared training utilities."""
import json
import numpy as np
import torch


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def huber(pred, target, delta=0.01):
    e = (pred - target).abs()
    q = torch.min(e, torch.full_like(e, delta))
    return (0.5 * q ** 2 + delta * (e - q)).mean()


def monotonic_loss(pred, I):
    """Weak discharge monotonicity: SOC must not rise while discharging."""
    dsoc = pred[:, 1:] - pred[:, :-1]
    dis = (I[:, 1:] < -0.01).float()
    return (torch.relu(dsoc) * dis).mean()


def metrics(true, pred):
    true = np.asarray(true, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = pred - true
    ae = np.abs(err)
    denom = np.sum((true - true.mean()) ** 2)
    return dict(
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        MAE=float(np.mean(ae)),
        MaxE=float(ae.max()),
        P95=float(np.percentile(ae, 95)),
        R2=float(1 - np.sum(err ** 2) / denom) if denom > 0 else 0.0,
    )


def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
