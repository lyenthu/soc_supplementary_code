# -*- coding: utf-8 -*-
"""Configuration for cross-chemistry SOC estimation.

All paths are relative to this file's parent directory, so the package
runs out of the box after unzipping.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                    # supplementary_code/
DATA = os.path.join(ROOT, 'data')
CELL_NPZ = os.path.join(DATA, 'cell_npz')
RESULTS = os.path.join(ROOT, 'results')
OUTPUTS = os.path.join(ROOT, 'outputs')
os.makedirs(OUTPUTS, exist_ok=True)

# ---------------- data ----------------
CHEMISTRIES = {"LCO": "Oxford_LCO", "NCA": "UL_PUR_NCA", "LFP": "TRI_Stanford_LFP"}

CELLS = {
    "LCO": ["OX_1-%d" % i for i in range(1, 9)],
    "NCA": ["N10-EX9", "N10-NA7", "N10-OV8", "N15-EX4", "N15-NA10", "N15-OV3",
            "N20-EX2", "N20-NA5", "N20-NA6", "N20-OV1", "R10-NA11", "R10-OV5",
            "R15-EX4", "R15-NA10", "R15-OV3", "R20-EX2", "R20-NA7", "R20-NA8",
            "R20-NA9", "R20-OV1"],
    "LFP": ["CH7", "CH10", "CH11", "CH13", "CH14", "CH19", "CH28", "CH29",
            "CH32", "CH36", "CH44", "CH48"],
}

V_LO, V_HI = 1.8, 4.3
EPS = 1e-8
SEQUENCE_LEN = 64

# ---------------- protocol ----------------
# Source domain: all cells except the first two of each chemistry.
# Target domain: the first two cells of the target chemistry.
TARGET_CELLS = {c: CELLS[c][:2] for c in CELLS}
SOURCE_CELLS = {c: CELLS[c][2:] for c in CELLS}

TASKS = {
    "LCO": {"source": ["LFP", "NCA"], "target": "LCO"},
    "NCA": {"source": ["LFP", "LCO"], "target": "NCA"},
    "LFP": {"source": ["NCA", "LCO"], "target": "LFP"},
}

# The cell used to report the main results (Tables II-IV).
FINAL_TEST = {"LCO": ["OX_1-5", "OX_1-6"], "NCA": ["N15-NA10", "N15-OV3"],
              "LFP": ["CH14", "CH19"]}

N_CYCLES_SOURCE = 10      # complete 64-point cycles taken from each source cell
# Target-domain split (see verify_split.py, which prints this from the data):
#   cycle index 0 -> few-shot adaptation (13 SOC anchors taken from it)
#   cycle index 1 -> held-out evaluation
ADAPT_CYCLE_INDEX = 0
TEST_CYCLE_INDEX = 1
N_ANCHORS = 13

# ---------------- model ----------------
TCN_CHANNELS = [64, 64, 64]
TCN_KERNEL = 3
TCN_DILATION = [1, 2, 4]
GRU_HIDDEN = 128
REG_HIDDEN = 64
SPLINE_INTERVALS = 12

# ---------------- training ----------------
LR = 1e-3
BATCH_SIZE = 32
EPOCHS = 30
SEEDS = [0, 1, 2]
HUBER_DELTA = 0.01
MONO_WEIGHT = 0.1

ADAPT_LR = 1e-3
ADAPT_STEPS = 300
CALIB_LR = 5e-3
CALIB_STEPS = 400
