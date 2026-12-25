"""Evaluate a design with several numbers of VMEC++ modes and print one JSON line per run.

python src/check_resolutions.py design.json 10 12 14     # 5-25 minutes per resolution
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import evaluator, spikes


def summary(modes, log10_qi, elongation, D):
    D = np.asarray(D); soft = float(D.min() - 1e-3 * np.log(np.exp(-(D - D.min()) / 1e-3).sum()))
    return dict(modes=modes, log10_qi=round(log10_qi, 4), max_elongation=round(elongation, 4), mercier_min=round(float(D.min()), 5),
                mercier_soft_min=round(soft, 5), negative_surfaces=int((D < 0).sum()), surfaces=len(D),
                mercier_min_spikes_removed=round(float(spikes.split(D)[0].min()), 5),
                all_checked_limits_met=bool(soft > 0 and log10_qi <= -4 and elongation <= 7))


if __name__ == "__main__":
    d = json.load(open(sys.argv[1])); design = json.dumps(d.get("design", d))
    for r in map(int, sys.argv[2:]):
        o = evaluator.evaluate(design, res=r)
        print(json.dumps(summary(r, float(np.log10(o["c"][10])), float(o["c"][2]), o["mercier"]) if o else {"modes": r, "converged": False}), flush=True)
