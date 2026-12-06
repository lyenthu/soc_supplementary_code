# Supplementary Code

Code and data for the manuscript:

> **A Deep State Conditioned Voltage Coordinate Warping Framework for
> Battery State of Charge Estimation**

This package reproduces the SOC estimation results reported in Tables II-IV
for the LCO, NCA and LFP test cells, together with the per-seed statistics
and the data-partition audit.

---

## 1. What is included

```
supplementary_code/
|-- code/
|   |-- config.py          configuration: model, training, data protocol
|   |-- data.py            loading and 64-point sequence construction
|   |-- model.py           TCN-GRU backbone + monotonic spline calibration
|   |-- train.py           shared losses and metric functions
|   |-- run_train.py       step 1 - pretrain on the two source chemistries
|   |-- run_adapt.py       step 2 - few-shot adaptation + spline calibration
|   |-- run_evaluate.py    step 3 - aggregate into Tables II-IV
|   `-- verify_split.py    data-partition audit (run this first)
|-- data/
|   `-- cell_npz/          40 cached cells (V, I, T, dt, SOC, cycle index)
`-- results/
    |-- metrics_LCO.json   per-seed and per-cell metrics
    |-- metrics_NCA.json
    |-- metrics_LFP.json
    `-- seed_detail.csv    36 rows = 12 cells x 3 seeds
```

---

## 2. Requirements

```
Python >= 3.8
torch  >= 2.0
numpy  >= 1.21
```

Install with `pip install -r requirements.txt`.

---

## 3. Data protocol (the part reviewers usually ask about)

`verify_split.py` prints all of this directly from the cached data.
Run it first:

```bash
cd code
python verify_split.py
```

**Source domain** - for a target chemistry, the source domain consists of
*all cells of the other two chemistries* (each contributing up to ten complete
64-point discharge cycles). A target chemistry is never used as its own source
domain.

**Target domain** - the two cells listed in `config.FINAL_TEST`.

**Target-cell split**

| use | cycle |
|---|---|
| few-shot adaptation (13 SOC anchors) | cycle 0 |
| held-out evaluation | cycle 1 |

The 13 anchors are sampled at

```
[0, 5, 10, 16, 21, 26, 32, 37, 42, 47, 52, 58, 63]
```

within the **adaptation** cycle. No SOC value from the evaluation cycle is
used at any point in training or calibration.

**Random seeds** - seeds 0/1/2 change only weight initialisation and the order
in which source batches are drawn. The data partition is identical across
seeds; target data are never resampled.

---

## 4. How to run

```bash
cd code

# 0) audit the partition (prints cycles, anchor indices, anchor SOC)
python verify_split.py

# 1) pretrain the backbone on the two source chemistries
python run_train.py                     # all targets, seeds 0-2
python run_train.py LCO 0               # single target / seed

# 2) few-shot adaptation + static monotonic calibration
python run_adapt.py                     # all 6 cells, seeds 0-2
python run_adapt.py LCO OX_1-5 0        # single cell / seed

# 3) aggregate into Tables II-IV
python run_evaluate.py
```

Intermediate weights and predictions are written to `outputs/`;
`results/table_II_IV.csv` is written by step 3.

---

## 5. Results already in this package

`results/` contains the numbers reported in the manuscript, so the tables can
be checked without running anything:

- `metrics_<CHEM>.json` - `per_seed` (12 rows) and `per_cell` (4 rows)
- `seed_detail.csv` - flat table, 36 rows = 12 cells x 3 seeds

Three-seed means:

| Chemistry | RMSE | MAE | MaxE | R^2 |
|---|---|---|---|---|
| LCO | 0.0081 | 0.0068 | 0.0199 | 0.9993 |
| NCA | 0.0070 | 0.0046 | 0.0251 | 0.9994 |
| LFP | 0.0066 | 0.0042 | 0.0221 | 0.9996 |

---

## 6. Model

```
SOC_t = sigmoid( f_theta(x_t) + W_phi(v_t) - v_t )
```

- `f_theta` - TCN (3 dilated causal conv layers, 64/64/64 channels,
  kernel 3, dilations 1/2/4) followed by a GRU (128 hidden units) and a
  two-layer regression head (64 hidden units, scalar output).
- `W_phi` - piecewise-linear spline on the normalised terminal voltage with
  12 knots. Slopes are `softplus(theta)`, normalised so that `W(0)=0` and
  `W(1)=1`. Initialised to the identity (`theta=0`), so the residual term is
  exactly zero at initialisation and the model starts numerically identical
  to the plain backbone.

The calibration is **static**: the spline depends only on `v_t`.

Parameter count: 108,353 (backbone) and 108,365 (with the 12 spline parameters).

---

## 7. A note on exact numerical reproduction

`run_train.py` trains the backbone from scratch, so the resulting weights
differ slightly from the ones used for the manuscript (different
hardware and library versions change floating-point reduction order).
End-to-end retraining therefore gives metrics close to, but not bit-identical
with, the reported tables.

The reported numbers are reproduced exactly by loading the manuscript
weights (`ft_*`) and re-running only the spline stage. This is the path used
to generate `results/`.

To check consistency, compare `results/seed_detail.csv` against
`run_evaluate.py` output on your machine: aggregate metrics should agree to
three or four decimal places, with the largest per-cell differences in MaxE
(which is a single-point statistic and is sensitive to seed noise).

---

## 8. License and contact

Released for peer review. Please contact the corresponding author
(chenkang@zzife.edu.cn) for reuse beyond review purposes.
