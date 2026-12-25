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

**`results/max_beta_nfp4_beta2p0_margin.json` passes the benchmark's scorer: all 7 constraints met, score 0.02019
(beta 2.0 %).** The score is from the benchmark's own evaluation, run locally with the workaround in `src/compat.py`.
It has not been submitted to the leaderboard.

How far the pass survives a change of numerical resolution (number of VMEC++ Fourier modes, 99 surfaces):

| Modes | log10 QI (limit -4) | Negative Mercier surfaces (of 88) | Lowest Mercier value without spikes | Same, `multires` design | Limits met |
| --- | --- | --- | --- | --- | --- |
| 9 | -4.021 | 28 | -0.6129 | -0.6913 | no |
| 10 (scorer) | -4.082 | 0 | 0.0132 | 0.0070 | yes |
| 11 | -4.069 | 2 | 0.0114 | 0.0051 | no |
| 12 | -4.053 | 1 | 0.0111 | 0.0036 | no |
| 13 | -4.010 | 1 | 0.0098 | 0.0030 | no |
| 14 | -4.023 | 0 | 0.0092 | 0.0023 | yes |
| 15 | -4.023 | 0 | 0.0083 | 0.0011 | yes |
| 16 | -4.032 | 2 | 0.0079 | 0.0005 | no |

- QI holds at every resolution tried.
- The smooth part of the Mercier profile now keeps a margin: it falls from 0.013 to 0.008 between 10 and 16 modes, while the
  previous design (`multires`) fell almost to zero.
- Isolated spikes remain. All limits are met at 10, 14 and 15 modes; at 11, 12, 13 and 16 one or two surfaces are negative.
  See the next section for what these spikes are.
- At 9 modes the design fails on many surfaces.

This is a valid benchmark entry with a better resolved margin, **not** a proof of Mercier stability.

### Are the spikes real?

Mostly not, but the design is not shown to be stable either. `src/mercier_check.py` computes the same criterion in a second way: the parallel
current comes from div J = 0 in straight-field-line angles instead of VMEC++'s collocation solve for B_s. Data: `results/mercier_spike_check.json`.

- **The solver's spikes are largely artefacts.** At the 7 surfaces where VMEC++ gave negative values (11 to 18 modes, down to -75), the check gives
  a positive value at 3 and only -0.005 to -0.04 at the other 4. Those 4 lie close to a rational surface.
- **Real singular surfaces exist, and the solver can miss them.** The iota profile crosses 12/13, 16/17 and 20/22 (= 10/11). Ideal theory with nested
  surfaces gives an infinite negative value there unless the resonant harmonic vanishes. At 10 modes the solver shows none of this.
- **Their strength is unresolved.** The resonant harmonic changes between 3e-5 and 2e-2 of the main one from 10 to 18 modes without a clear limit. At 13 and
  15 modes the check is negative over wide regions for this reason; at 10, 12 and 16 modes it is positive everywhere away from the rationals.
- At 16 modes, away from the rationals, the two methods agree to about 5 % (median); at 10 and 11 modes to 26-30 %, and at 13 modes they do not agree.

Checked with a manufactured solution (`tests/test_mercier_check.py`, agreement to rounding error). Turning VMEC++'s force-balance option off (`lbsubs=False`) was
also tried at 10 modes; it gave negative values almost everywhere and was not used, since it relies on less accurate radial differences.

### Records

| Record | Beta | Constraints met | What fails (normalized violation) |
| --- | --- | --- | --- |
| `results/max_beta_nfp4_beta2p0_margin.json` | 2.02 % | **7 of 7** | nothing at the scorer's resolution; see the table above |
| `results/max_beta_nfp4_beta2p0_multires.json` | 2.02 % | **7 of 7** | nothing at the scorer's resolution; passes at 10, 12 and 14 modes |
| `results/max_beta_nfp4_beta2p0_feasible.json` | 2.00 % | **7 of 7** | nothing at the scorer's resolution, fails at 9, 11 and 12 modes |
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
| `src/spikes.py` | separates isolated Mercier spikes from the smooth profile and measures their amplitude |
| `src/evaluator.py` | hot-restarted VMEC++ evaluation returning residual vectors |
| `src/mercier_check.py` | second, independent evaluation of the Mercier criterion from a VMEC++ `wout` file |
| `src/check_resolutions.py` | repeats the evaluation with other numbers of Fourier modes |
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
- A spike has the shape -a^2 / (i - x)^2 in the surface index i. The amplitude a varies smoothly with the plasma shape, so adding it
  as a residual removed the spikes at the two resolutions it was applied to (10 and 14 modes).
- An iota profile close to 1/4 per field period lowers the Mercier values near the axis at high resolution. Moving it from 0.235-0.246
  to 0.226-0.237 fixed most of that.
- Near the axis (s < 0.3) the Mercier value from 51 surfaces can even have the wrong sign compared with 99.
- Gamma_c needs at least 51 surfaces (31 gave values about ten times too small in one design).
- 2-3 % beta was easier to make Mercier stable than 1 %: the pressure deepens the magnetic well and lowers Gamma_c.
- The scorer's QI value has kinks from global min/max normalization. A smoothed residual gave usable slopes, but only
  with small finite-difference steps (0.004 of the coefficient scale; 0.02 overestimated the gain about twofold).

These come from a handful of designs with 3 and 4 field periods and are not general results.
