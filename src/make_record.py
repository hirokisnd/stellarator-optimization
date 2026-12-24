"""Merge a design and its score record into one self-describing JSON file and refresh results/index.json.

python src/make_record.py design.json score.json results/<name>.json "how it was made"
"""
import glob, json, os, sys
design, rec = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
out, note = sys.argv[3], sys.argv[4]
json.dump({
    "schema": "stellarator-design-record/1",
    "problem": rec["problem"], "feasible": rec["feasible"], "score": rec["score"], "objective": rec["objective"],
    "scored_by": "constellaration main @ 8c54bed with vmecpp 0.9.5, src/score.py (includes src/compat.py workaround)",
    "constraints": rec["constraints"], "metrics": rec["metrics"], "provenance": note,
    "author": "Claude (AI model), operated by the repository owner",
    "design": {"boundary": design["boundary"], "pressure": design["pressure"]},
}, open(out, "w"), indent=1)
index = []
for f in sorted(glob.glob("results/*.json")):
    d = json.load(open(f))
    if isinstance(d, dict) and d.get("schema") == "stellarator-design-record/1":
        index.append({"file": f, "problem": d["problem"], "feasible": d["feasible"], "score": d["score"], "objective": d["objective"],
                      "failed_constraints": [k for k, v in d["constraints"].items() if not v["satisfied"]],
                      "n_field_periods": d["design"]["boundary"]["n_field_periods"]})
json.dump(index, open("results/index.json", "w"), indent=1)
