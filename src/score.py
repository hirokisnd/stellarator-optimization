"""Score a finite-beta design with the benchmark's own evaluator and print one JSON record.

python src/score.py design.json [max_beta|simple_to_build_finite_beta]
"""
import json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np
import compat
from constellaration import problems

compat.apply()
name = sys.argv[2] if len(sys.argv) > 2 else "max_beta"
problem = {"max_beta": problems.MaximumBetaQIStellarator,
           "simple_to_build_finite_beta": problems.SimpleToBuildFiniteBetaQIStellarator}[name]()
names = ["aspect_ratio", "edge_iota", "log10_qi", "mirror_ratio", "max_elongation", "mercier", "nemov_gamma_c",
         "min_beta", "min_beta_peaking", "max_beta_peaking"]
design = problems.Design.model_validate_json(open(sys.argv[1]).read())
seen = {}
original = problem._normalized_constraint_violations
def record(metrics):
    seen["m"] = metrics
    return original(metrics)
object.__setattr__(problem, "_normalized_constraint_violations", record)
start = time.time(); result = problem.evaluate(design); m = seen["m"]
v = np.asarray(original(m)); strict = {"mercier", "nemov_gamma_c"} | ({"aspect_ratio"} if name == "max_beta" else set())
print(json.dumps({
    "design_file": os.path.basename(sys.argv[1]), "problem": name,
    "score": result.score, "objective": result.objective, "feasible": bool(problem.is_feasible(m)),
    "constraints": {n: {"normalized_violation": float(x), "satisfied": bool(x < 0 if n in strict else x <= 0)}
                    for n, x in zip(names, v)},
    "metrics": {k: (list(x) if isinstance(x, (list, tuple)) else x) for k, x in m.model_dump().items() if x is not None},
    "n_field_periods": design.boundary.n_field_periods, "seconds": round(time.time() - start),
}))
