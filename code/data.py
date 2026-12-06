# -*- coding: utf-8 -*-
"""Data loading and 64-point sequence construction."""
import os
import numpy as np
import config as C


def load_cell(chem, cell):
    """Load one cached cell: keys V, I, T, t_cum, cyc, soc."""
    p = os.path.join(C.CELL_NPZ, "%s__%s.npz" % (chem, cell))
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p)


def build_dt(t_cum, cyc):
    dt = np.zeros_like(t_cum)
    for c in np.unique(cyc):
        idx = np.where(cyc == c)[0]
        if len(idx) > 1:
            dt[idx[1:]] = np.diff(t_cum[idx])
            dt[idx[0]] = dt[idx[1]]
    return np.clip(dt, 0.0, None)


def normalize_v(V):
    return (V - C.V_LO) / (C.V_HI - C.V_LO)


def build_features(d, stats=None):
    V = d['V'].astype(np.float32)
    I = d['I'].astype(np.float32)
    T = d['T'].astype(np.float32)
    t_cum = d['t_cum'].astype(np.float32)
    cyc = d['cyc']
    soc = d['soc'].astype(np.float32)
    V_norm = normalize_v(V)
    dt = build_dt(t_cum, cyc)
    if stats is not None:
        I_z = (I - stats['I_mean']) / (stats['I_std'] + C.EPS)
        T_z = (T - stats['T_mean']) / (stats['T_std'] + C.EPS)
        dt_z = (np.log1p(dt) - stats['dt_mean']) / (stats['dt_std'] + C.EPS)
    else:
        I_z, T_z, dt_z = I, T, np.log1p(dt)
    return V_norm, I_z, T_z, dt_z, soc, cyc


def compute_stats(cells):
    Is, Ts, Dts = [], [], []
    for chem, cell in cells:
        d = load_cell(chem, cell)
        _, I, T, dt, _, _ = build_features(d, None)
        Is.append(I); Ts.append(T); Dts.append(np.log1p(dt))
    I = np.concatenate(Is); T = np.concatenate(Ts); Dt = np.concatenate(Dts)
    return dict(I_mean=float(I.mean()), I_std=float(I.std()),
                T_mean=float(T.mean()), T_std=float(T.std()),
                dt_mean=float(Dt.mean()), dt_std=float(Dt.std()))


def build_full_sequences(cells, stats, L=64):
    """One complete discharge cycle -> one (L, 4) sequence."""
    Xs, Ss = [], []
    for chem, cell in cells:
        d = load_cell(chem, cell)
        V_norm, I_z, T_z, dt_z, soc, cyc = build_features(d, stats)
        feat = np.stack([V_norm, I_z, T_z, dt_z], axis=1).astype(np.float32)
        for c in np.unique(cyc):
            m = cyc == c
            if m.sum() != L:
                continue
            Xs.append(feat[m]); Ss.append(soc[m])
    X = np.stack(Xs).astype(np.float32)
    S = np.stack(Ss).astype(np.float32)
    return X, S
