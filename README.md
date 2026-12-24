# Stellarator shape optimization (finite-beta QI, ConStellaration)

Stellarator plasma shapes for the finite-pressure `max_beta` problem of
[ConStellaration](https://github.com/proximafusion/constellaration), with every result stored
as one self-describing JSON file. Everything here is produced by Claude, an AI model.

ステラレーター(ねじれた磁場でプラズマを閉じ込める核融合炉)の形状を、公開課題集の採点プログラムで改良した記録です。
AI が読み込みやすいよう、結果はすべて JSON にまとめています。

## Read the data

- `results/index.json`: list of all records with `feasible`, `score`, `failed_constraints`.
- `results/*.json`: schema `stellarator-design-record/1`. Keys: `problem`, `feasible`, `score`, `objective`,
  `constraints` (normalized violation, <= 0 is satisfied), `metrics` (all scorer outputs),
  `provenance`, `design` (boundary Fourier coefficients and pressure; the scorer's input format).

## Status (2026-12-25)

**One design passes the benchmark's scorer: all 7 constraints met, score 0.02003 (beta 2.0 %).**
The score is from the benchmark's own evaluation, run locally with the workaround in `src/compat.py`.
It has not been submitted to the leaderboard.

**The pass depends on the numerical resolution.** With 9, 11 or 12 Fourier modes instead of the scorer's 10, the same
shape has a QI residual 2-6 % over the limit and negative Mercier values on 30-41 surfaces. So this is a valid benchmark entry,
but not evidence that the plasma is Mercier stable. The numbers are in the record under `resolution_check`.

| Record | Beta | Constraints met | What fails (normalized violation) |
| --- | --- | --- | --- |
| `results/max_beta_nfp4_beta2p0_feasible.json` | 2.00 % | **7 of 7** | nothing at the scorer's resolution |
| `results/max_beta_nfp4_beta2p0.json` | 2.00 % | 4 of 7 | QI 0.0007, elongation 0.0025, Mercier 0.0011 |
| `results/max_beta_nfp4_beta3p2.json` | 3.16 % | 6 of 7 | Mercier 1.14: negative at every scored surface |

## Problem

Maximize the volume-averaged beta subject to: aspect ratio < 12; edge |iota|/nfp >= 0.225;
QI residual <= 1e-4; edge mirror ratio <= 0.2; elongation <= 7; soft minimum of the normalized Mercier
profile (s >= 0.1) > 0; mean Nemov Gamma_c < 0.01. An infeasible design scores 0.

## Code

| File | Purpose |
| --- | --- |
| `src/gn.py` | Gauss-Newton optimizer on the whole QI residual vector plus pointwise mirror and Mercier terms |
| `src/evaluator.py` | hot-restarted VMEC++ evaluation returning residual vectors |
| `src/score.py` | the benchmark's own evaluation, printed as JSON |
| `src/make_record.py` | merges design and score into `results/` |
| `src/compat.py` | workaround: the scorer raises a validation error if VMEC++ restarted during a run |
| `archive/` | earlier attempt at the vacuum `simple-to-build` problem (infeasible) |

```bash
sudo apt-get install build-essential cmake ninja-build gfortran libnetcdf-dev liblapack-dev
python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python src/score.py design.json > score.json     # 2-4 minutes
```

`design.json` is the `design` object of a record.

## Observations useful to other optimizers

- The Mercier profile computed by VMEC++ has isolated spikes on single surfaces. Their position changes with the
  number of Fourier modes, so a profile that is clean at low resolution can fail at the scorer's
  (10 poloidal, 10 toroidal modes, 99 surfaces). Final steps must use the scorer's resolution.
- Near the axis (s < 0.3) the Mercier value from 51 surfaces can even have the wrong sign compared with 99.
- Gamma_c needs at least 51 surfaces (31 gave values about ten times too small in one design).
- 2-3 % beta was easier to make Mercier stable than 1 %: the pressure deepens the magnetic well and lowers Gamma_c.
- The scorer's QI value has kinks from global min/max normalization. A smoothed residual gave usable slopes, but only
  with small finite-difference steps (0.004 of the coefficient scale; 0.02 overestimated the gain about twofold).

These come from a handful of designs with 3 and 4 field periods and are not general results.
