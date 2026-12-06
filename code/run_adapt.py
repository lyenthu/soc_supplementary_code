# -*- coding: utf-8 -*-
"""Step 2: few-shot target-domain adaptation + static monotonic calibration.

Two stages, both using ONLY the adaptation cycle (cycle 0) of the target cell:

  Stage A  unfreeze GRU last layer + regression head, fine-tune on the 13
           SOC anchors sampled uniformly from the adaptation cycle.
  Stage B  freeze everything, fit the 12-knot monotonic spline on the same
           13 anchors. The spline is identity-initialised, so stage B starts
           numerically equal to stage A and only learns a correction.

Usage:
    python run_adapt.py                 # all cells, seeds 0-2
    python run_adapt.py LCO OX_1-5 0
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D
import train as T
from model import SOCModel

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def anchor_indices(n_points, n_anchors=C.N_ANCHORS):
    return np.linspace(0, n_points - 1, n_anchors).round().astype(int)


def run(chem, cell, seed):
    ck = torch.load(os.path.join(C.OUTPUTS, 'base_%s_seed%d.pt' % (chem, seed)),
                    map_location='cpu')
    stats = ck['stats']

    model = SOCModel(channels=C.TCN_CHANNELS, kernel=C.TCN_KERNEL,
                     dilations=C.TCN_DILATION, gru_hidden=C.GRU_HIDDEN,
                     reg_hidden=C.REG_HIDDEN, intervals=C.SPLINE_INTERVALS,
                     use_warp=True).to(DEV)
    model.load_state_dict(ck['state_dict'], strict=False)

    d = D.load_cell(chem, cell)
    Vn, Iz, Tz, dtz, soc, cyc = D.build_features(d, stats)
    feat = np.stack([Vn, Iz, Tz, dtz], 1).astype(np.float32)

    ucyc = np.unique(cyc)
    cm = cyc == ucyc[C.ADAPT_CYCLE_INDEX]
    tm = cyc == ucyc[C.TEST_CYCLE_INDEX]
    fc, sc = feat[cm], soc[cm]
    ft, st = feat[tm], soc[tm]

    aidx = anchor_indices(len(sc))
    tgt = torch.as_tensor(sc[aidx], dtype=torch.float32, device=DEV)
    ix = torch.as_tensor(aidx, device=DEV)
    xc = torch.from_numpy(np.ascontiguousarray(fc[None])).to(DEV)

    # ---- Stage A: GRU last layer + head ----
    for p in model.parameters():
        p.requires_grad = False
    for p in model.reg.parameters():
        p.requires_grad = True
    for name, p in model.encoder.gru.named_parameters():
        # only the last of the (possibly stacked) layers
        if 'weight_ih_l%d' % (model.encoder.gru.num_layers - 1) in name or \
           'weight_hh_l%d' % (model.encoder.gru.num_layers - 1) in name or \
           'bias_ih_l%d' % (model.encoder.gru.num_layers - 1) in name or \
           'bias_hh_l%d' % (model.encoder.gru.num_layers - 1) in name:
            p.requires_grad = True

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=C.ADAPT_LR)
    for _ in range(C.ADAPT_STEPS):
        model.train(); opt.zero_grad()
        pr = model(xc)
        T.huber(pr[0, ix], tgt, C.HUBER_DELTA).backward()
        opt.step()

    # ---- Stage B: spline only ----
    for p in model.parameters():
        p.requires_grad = False
    for p in model.spline.parameters():
        p.requires_grad = True
    opt2 = torch.optim.Adam(model.spline.parameters(), lr=C.CALIB_LR)
    for _ in range(C.CALIB_STEPS):
        model.train(); opt2.zero_grad()
        pr = model(xc)
        T.huber(pr[0, ix], tgt, C.HUBER_DELTA).backward()
        opt2.step()

    # ---- evaluate on the held-out cycle ----
    model.eval()
    with torch.no_grad():
        pt, uw, al = model(torch.from_numpy(np.ascontiguousarray(ft[None])).to(DEV),
                           return_warp=True)
    pred = pt[0].cpu().numpy()
    mm = T.metrics(st, pred)
    mm['warp_strength'] = float(np.abs(al[0].cpu().numpy() - 1).max())

    np.savez(os.path.join(C.OUTPUTS, 'pred_%s_%s_seed%d.npz' % (chem, cell, seed)),
             pred=pred, true=st, anchor_idx=aidx)
    torch.save({'state_dict': model.state_dict(), 'stats': stats,
                'target': chem, 'cell': cell, 'seed': seed,
                'anchor_idx': aidx.tolist()}, 
               os.path.join(C.OUTPUTS, 'final_%s_%s_seed%d.pt' % (chem, cell, seed)))

    print('%s %-10s s%d  RMSE=%.4f MAE=%.4f MaxE=%.4f R2=%.4f'
          % (chem, cell, seed, mm['RMSE'], mm['MAE'], mm['MaxE'], mm['R2']))
    return mm


if __name__ == '__main__':
    if len(sys.argv) >= 4:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        rows = []
        for chem, cells in C.FINAL_TEST.items():
            for cell in cells:
                for sd in C.SEEDS:
                    rows.append({'chem': chem, 'cell': cell, 'seed': sd,
                                 **run(chem, cell, sd)})
        T.save_json(os.path.join(C.OUTPUTS, 'metrics_all.json'), rows)
        import numpy as np
        print()
        for chem in C.FINAL_TEST:
            rs = [r for r in rows if r['chem'] == chem]
            print('%-4s mean RMSE=%.4f MaxE=%.4f R2=%.4f'
                  % (chem, np.mean([r['RMSE'] for r in rs]),
                     np.mean([r['MaxE'] for r in rs]),
                     np.mean([r['R2'] for r in rs])))
