"""Collects the numbers behind the figures of "Loops Buy Steps, Not Reading" from a checkout of the
research repo (avp1598/grasp at 8d394d6) into one small JSON file.

    python3 extract.py <path to grasp checkout> > data/figures.json

Everything is read from saved result files; nothing is re-run.
  resultsR08/results.json            scores per arm (seed means), loop curves
  runsR08/ctf/T-*_s*.jsonl.gz        synthetic per-cell scores, per loop count
  runsR0{6,8}/mtf/*.jsonl.gz         NESTFUL per-call bits (real-only plain arms are R0.6's saved runs)
  runsR06/partM/test.jsonl           NESTFUL's maths items with their reference plans
"""
import collections
import gzip
import json
import sys

root = sys.argv[1].rstrip("/")


def jl(path):
    with gzip.open(f"{root}/{path}", "rt") as fh:
        return [json.loads(line) for line in fh]


results = json.load(open(f"{root}/resultsR08/results.json"))
out = {"source": "avp1598/grasp @ 8d394d65c8e4ccb66d08c99ca67c7eff1a8e3dab"}

# ---- 1. the dial: first call right against loop count, synthetic real-format plans
dial = {}
for arm in ("T-L", "T-P350", "T-P230"):
    cells = collections.defaultdict(list)
    for seed in (0, 1):
        seen = {}
        for rec in jl(f"runsR08/ctf/{arm}_s{seed}.jsonl.gz"):
            if rec["kind"] != "WF":
                continue
            # a cell scored at its schedule loop count is stored once, flagged "sched"; it is the same measurement
            seen[(rec["fmt"], rec["depth"], rec["P"])] = rec["ct"]["first"][0]
        for key, value in seen.items():
            cells[key].append(value)
    for (fmt, depth, P), vals in sorted(cells.items()):
        assert len(vals) == 2, (arm, fmt, depth, P, vals)
        dial.setdefault(arm, {}).setdefault(f"{fmt}{depth}", {})[str(P)] = round(sum(vals) / 2, 4)
out["dial_first_call"] = {
    "T-L": {k: dial["T-L"][k] for k in ("std4", "std8", "std11", "deep12", "deep14", "deep16")},
    "T-P350": {k: dial["T-P350"][k]["1"] for k in ("std4", "std8", "std11", "deep12", "deep14", "deep16")},
    "T-P230": {k: dial["T-P230"][k]["1"] for k in ("std4", "std8", "std11", "deep12", "deep14", "deep16")},
}

# ---- 2. NESTFUL scores at each arm's dev-chosen loop count
scores = {}
for arm in ("D-P350", "D-P230", "D-L-none", "D-L", "D-L-full", "T-P350", "T-P230", "T-L"):
    s = results["scores"][f"{arm}@P_star"]
    scores[arm] = {
        "P": s["P"],
        "whole_plans_all": round(s["all"]["item_exact"], 4),
        "per_call_unsolved": round(s["unsolved"]["call_share"], 4),
        "whole_plans_in_range": round(s["in_range"]["item_exact"], 4),
        "per_call_deeper": round(s["deeper"]["call_share"], 4),
        "seeds": len(s["all"]["per_seed_item"]),
    }
out["nestful_scores"] = scores

# ---- 3. more loops on real items: per-call accuracy on the 308 deeper items against loop count
out["nestful_by_loops"] = {
    arm: {P: {"whole_plans_all": round(v["all"]["item"], 4), "per_call_deeper": round(v["deeper"]["share"], 4)}
          for P, v in results["loop_curves"][arm].items()}
    for arm in ("T-L", "D-L")
}

# ---- 4. the check: per-call accuracy by how many earlier results the call uses
test = [json.loads(line) for line in open(f"{root}/runsR06/partM/test.jsonl")]


def n_refs(call):
    return sum(1 for a in call["args"] if isinstance(a, str) and a.startswith("#"))


def by_dependency(files, P, in_range_only):
    exact = collections.defaultdict(lambda: [0, 0])
    fn = collections.defaultdict(lambda: [0, 0])
    has_fn = True
    for path in files:
        rec = next(r for r in jl(path) if r["set"] == "test" and r["kind"] == "WF" and r["P"] == P)
        fn_bits = rec.get("fn_right_bits")
        has_fn = has_fn and fn_bits is not None
        for i, (item, bits) in enumerate(zip(test, rec["calls_exact_bits"])):
            if in_range_only and item["D"] > 3:
                continue
            assert len(bits) == len(item["calls"])
            for j, call in enumerate(item["calls"]):
                k = n_refs(call)
                exact[k][0] += bits[j] == "1"
                exact[k][1] += 1
                if fn_bits is not None:
                    fn[k][0] += fn_bits[i][j] == "1"
                    fn[k][1] += 1
    row = {"calls": {str(k): exact[k][1] // len(files) for k in sorted(exact)},
           "call_exact": {str(k): round(exact[k][0] / exact[k][1], 4) for k in sorted(exact)}}
    if has_fn:
        row["function_right"] = {str(k): round(fn[k][0] / fn[k][1], 4) for k in sorted(fn)}
    return row


arms = {
    "D-P350": (["runsR06/mtf/M-P350_s0.jsonl.gz", "runsR06/mtf/M-P350_s1.jsonl.gz"], 1),
    "D-P230": (["runsR06/mtf/M-P230_s0.jsonl.gz", "runsR06/mtf/M-P230_s1.jsonl.gz"], 1),
    "T-P350": (["runsR08/mtf/T-P350_s0.jsonl.gz", "runsR08/mtf/T-P350_s1.jsonl.gz"], 1),
    "T-P230": (["runsR08/mtf/T-P230_s0.jsonl.gz", "runsR08/mtf/T-P230_s1.jsonl.gz"], 1),
    "D-L": (["runsR08/mtf/D-L_s0.jsonl.gz", "runsR08/mtf/D-L_s1.jsonl.gz"], 8),
    "T-L": (["runsR08/mtf/T-L_s0.jsonl.gz", "runsR08/mtf/T-L_s1.jsonl.gz"], 8),
}
out["by_earlier_results_used"] = {
    "all_items": {arm: by_dependency(files, P, False) for arm, (files, P) in arms.items()},
    "in_range_items": {arm: by_dependency(files, P, True) for arm, (files, P) in arms.items()},
}

json.dump(out, sys.stdout, indent=1)
print()
