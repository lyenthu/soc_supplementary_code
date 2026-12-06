# -*- coding: utf-8 -*-
"""Step 1: pretrain the TCN-GRU backbone on the two source chemistries.

Usage:
    python run_train.py                 # all target chemistries, seeds 0-2
    python run_train.py LCO 0           # single target / seed

Outputs: outputs/base_<chem>_seed<k>.pt
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D
import train as T
from model import SOCModel, count_params

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run(target, seed, epochs=C.EPOCHS):
    T.set_seed(seed)
    task = C.TASKS[target]

    src_cells = [(c, cell) for c in task['source'] for cell in C.SOURCE_CELLS[c]]
    stats = D.compute_stats(src_cells)
    X, S = D.build_full_sequences(src_cells, stats, C.SEQUENCE_LEN)

    # raw current for the monotonicity term
    Is = []
    for chem, cell in src_cells:
        d = D.load_cell(chem, cell)
        _, I_z, _, _, _, cyc = D.build_features(d, stats)
        for c in np.unique(cyc):
            m = cyc == c
            if m.sum() == C.SEQUENCE_LEN:
                Is.append(I_z[m])
    I_raw = np.stack(Is).astype(np.float32)

    print('[%s seed%d] source sequences=%d' % (target, seed, len(S)))
    model = SOCModel(channels=C.TCN_CHANNELS, kernel=C.TCN_KERNEL,
                     dilations=C.TCN_DILATION, gru_hidden=C.GRU_HIDDEN,
                     reg_hidden=C.REG_HIDDEN, intervals=C.SPLINE_INTERVALS,
                     use_warp=False).to(DEV)
    print('[%s seed%d] params=%d' % (target, seed, count_params(model)))

    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    Xt = torch.from_numpy(X).to(DEV)
    St = torch.from_numpy(S).to(DEV)
    It = torch.from_numpy(I_raw).to(DEV)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(S))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), C.BATCH_SIZE):
            idx = perm[i:i + C.BATCH_SIZE]
            opt.zero_grad()
            pred = model(Xt[idx])
            loss = (T.huber(pred, St[idx], C.HUBER_DELTA)
                    + C.MONO_WEIGHT * T.monotonic_loss(pred, It[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1
        if ep % 10 == 9 or ep == 0:
            print('  epoch %d loss=%.5f' % (ep + 1, tot / max(nb, 1)))

    out = os.path.join(C.OUTPUTS, 'base_%s_seed%d.pt' % (target, seed))
    torch.save({'state_dict': model.state_dict(), 'stats': stats,
                'target': target, 'seed': seed}, out)
    print('[%s seed%d] saved %s' % (target, seed, out))
    return out


if __name__ == '__main__':
    if len(sys.argv) >= 3:
        run(sys.argv[1], int(sys.argv[2]))
    else:
        for tgt in ('LCO', 'NCA', 'LFP'):
            for sd in C.SEEDS:
                run(tgt, sd)
