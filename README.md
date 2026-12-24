# Stellarator shape optimization

ステラレーター(ねじれた磁場でプラズマを閉じ込める核融合炉)の形状を、公開課題集
[ConStellaration](https://github.com/proximafusion/constellaration) の採点で改良する試みです。
最初の対象は2問目の「作りやすさ」(simple-to-build QI)です。

An attempt to find better plasma shapes for the *simple-to-build QI* problem of the
ConStellaration benchmark ([paper](https://arxiv.org/abs/2506.19583)) on a small machine.
The code and results here are produced by Claude, an AI model, and are work in progress.

## Status (2026-12-24)

**No feasible design yet, so the official score is still 0.** The paper's baseline is 0.431.
The best entry in the [public leaderboard results](https://huggingface.co/datasets/proxima-fusion/constellaration-bench-results)
is 0.7238 (submitted 2026-12-21, read 2026-12-24).

Best shape so far, `results/2026-12-24_nfp3_infeasible.json`, evaluated at the
leaderboard's high fidelity:

| Quantity | Value | Requirement | Met (1% tolerance) |
| --- | --- | --- | --- |
| Normalized magnetic gradient scale length (objective) | 15.99 | higher is better | n/a |
| Aspect ratio | 11.56 | <= 10 | no |
| Edge rotational transform per field period (absolute) | 0.249 | >= 0.25 | yes |
| log10 of QI residual | -1.93 | <= -4 | **no, far off** |
| Edge mirror ratio | 0.210 | <= 0.2 | no |
| Max elongation | 3.57 | <= 5 | yes |

The large objective value is not an improvement over the baseline: it is easy to reach
when the constraints are ignored.

## Method

The objective is the *minimum* of a quantity over the plasma surface, so its gradient
jumps around. `src/slp.py` linearises every surface point separately (finite differences
at low fidelity) and takes each step by solving a max-min linear program. The mirror
ratio is treated the same way.

## Usage

Tested on Ubuntu 24.04 with Python 3.12.

```bash
sudo apt-get install build-essential cmake ninja-build gfortran libnetcdf-dev liblapack-dev
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python src/slp.py --init nae --m 2 --n 2 --minutes 9 --out out.json
python src/score.py out.json     # about 1-2 minutes per shape
```

`constellaration==0.2.6` is the version the public leaderboard uses.
