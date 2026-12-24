"""Score one boundary with the leaderboard's own evaluator (constellaration==0.2.6)."""
import sys
import warnings

warnings.filterwarnings("ignore")
from constellaration import forward_model, problems
from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier

problem = problems.SimpleToBuildQIStellarator()
with open(sys.argv[1]) as f:
    boundary = SurfaceRZFourier.model_validate_json(f.read())
settings = forward_model.ConstellarationSettings.default_high_fidelity()
metrics, _ = forward_model.forward_model(boundary, settings=settings)
names = ["aspect_ratio", "edge_iota", "log10_qi", "mirror_ratio", "max_elongation"]
violations = problem._normalized_constraint_violations(metrics)
print(metrics.model_dump_json(indent=2))
for name, v in zip(names, violations):
    print(f"{name:15s} normalized violation {v:+.4f}  {'ok' if v <= 0.01 else 'VIOLATED'}")
feasible = problem.is_feasible(metrics)
print("feasible:", feasible)
print("official score:", float(problem._score(metrics)) if feasible else 0.0)
