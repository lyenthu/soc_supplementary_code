# -*- coding: utf-8 -*-
"""Step 3: aggregate per-seed results into Tables II-IV and seed statistics.

Usage:
    python run_evaluate.py

Reads outputs/metrics_all.json (produced by run_adapt.py) and writes
results/table_II_IV.csv plus a printed summary.
"""
import os, sys, csv, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

NAME = {'LCO': 'Table II', 'NCA': 'Table III', 'LFP': 'Table IV'}
LABEL = {'OX_1-5': 'LCO-1', 'OX_1-6': 'LCO-2', 'OX_1-7': 'LCO-3', 'OX_1-8': 'LCO-4',
         'N15-NA10': 'NCA-1', 'N15-OV3': 'NCA-2', 'R20-NA9': 'NCA-3', 'R10-NA11': 'NCA-4',
         'CH14': 'LFP-1', 'CH19': 'LFP-2', 'CH7': 'LFP-3', 'CH10': 'LFP-4'}

src = os.path.join(C.OUTPUTS, 'metrics_all.json')
if not os.path.exists(src):
    raise SystemExit('run run_adapt.py first (%s missing)' % src)

rows = json.load(open(src, encoding='utf-8'))

# ---------- per-chemistry tables ----------
out_csv = os.path.join(C.RESULTS, 'table_II_IV.csv')
with open(out_csv, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['Table', 'Chemistry', 'Test cell', 'Cell id', 'RMSE', 'MAE', 'MaxE', 'R2'])
    for chem in ('LCO', 'NCA', 'LFP'):
        cells = list(dict.fromkeys(r['cell'] for r in rows if r['chem'] == chem))
        for cell in cells:
            rs = [r for r in rows if r['chem'] == chem and r['cell'] == cell]
            w.writerow([NAME[chem], chem, LABEL.get(cell, cell), cell,
                        '%.4f' % np.mean([r['RMSE'] for r in rs]),
                        '%.4f' % np.mean([r['MAE'] for r in rs]),
                        '%.4f' % np.mean([r['MaxE'] for r in rs]),
                        '%.4f' % np.mean([r['R2'] for r in rs])])
        means = ['%.4f' % np.mean([r[k] for r in rows if r['chem'] == chem])
                 for k in ('RMSE', 'MAE', 'MaxE', 'R2')]
        w.writerow([NAME[chem], chem, 'Mean', '-', *means])

print('wrote', out_csv)

# ---------- printed summary ----------
print()
print('%-6s %-12s %8s %8s %8s %8s' % ('Chem', 'Cell', 'RMSE', 'MAE', 'MaxE', 'R2'))
for chem in ('LCO', 'NCA', 'LFP'):
    cells = list(dict.fromkeys(r['cell'] for r in rows if r['chem'] == chem))
    for cell in cells:
        rs = [r for r in rows if r['chem'] == chem and r['cell'] == cell]
        print('%-6s %-12s %8.4f %8.4f %8.4f %8.4f'
              % (chem, LABEL.get(cell, cell),
                 np.mean([r['RMSE'] for r in rs]), np.mean([r['MAE'] for r in rs]),
                 np.mean([r['MaxE'] for r in rs]), np.mean([r['R2'] for r in rs])))
    print('%-6s %-12s %8.4f %8.4f %8.4f %8.4f'
          % (chem, 'Mean', np.mean([r['RMSE'] for r in rows if r['chem'] == chem]),
             np.mean([r['MAE'] for r in rows if r['chem'] == chem]),
             np.mean([r['MaxE'] for r in rows if r['chem'] == chem]),
             np.mean([r['R2'] for r in rows if r['chem'] == chem])))
