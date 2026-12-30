"""Step 9: two variants of robot C on the reaches of step 3. Plan and success rules: NEXT_EXPERIMENTS.md."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E
from toolhelper.belief import go_limit
from toolhelper.stats import fmt, mean_ci

ROOT = Path(__file__).parents[1]
N, SEED = 100, {"fixed": 1000, "random": 2000}
VARIANTS = {"C": {}, "commit": dict(correct=False), "margin": dict(margin=0.20)}


def main():
    c = json.load(open(ROOT / "results/step2_costs.json"))
    limit, jobs = go_limit(c["saved"], c["lost"]), []
    for order in SEED:
        reaches, tracks, priors = E.make_runs(order, N, SEED[order])
        for i in range(N):
            for name, extra in VARIANTS.items():
                jobs.append((reaches[i], tracks[i], priors[i], dict(kind="C", limit=limit, **extra), dict(order=order, robot=name, run=i), None))
    rows = E.run_all(jobs, E.default_holder())
    E.write_csv(ROOT / "results/step9_raw.csv", rows)
    old = [r for r in csv.DictReader(open(ROOT / "results/step3_raw.csv")) if r["factor"] == "1"]
    g = lambda o, k, key="time": np.array([r[key] for r in rows if r["order"] == o and r["robot"] == k], float)
    h = lambda o, k, key="time": np.array([r[key] for r in old if r["order"] == o and r["robot"] == k], float)
    for o in SEED:
        assert np.allclose(g(o, "C"), h(o, "C"), atol=1e-4), "robot C must repeat step 3 exactly"
    md = ["| work order | robot | time until the tool is there [s] | minus C, same reaches [s] | wrong starts per run | wrong tools fetched | completed |", "|---|---|---|---|---|---|---|"]
    for o in SEED:
        for k in VARIANTS:
            md.append(f"| {o} | {k} | {fmt(g(o, k))} | {'' if k == 'C' else fmt(g(o, k) - g(o, 'C'), 3)} | {fmt(g(o, k, 'wrong_starts'))} | "
                      f"{int(g(o, k, 'wrong_fetch').sum())} | {int(g(o, k, 'ok').sum())}/{N} |")
    d = {(o, k): mean_ci(g(o, k) - g(o, "C")) for o in SEED for k in ("commit", "margin")}
    share = d["random", "commit"][0] / (h("random", "B") - h("random", "C")).mean()
    ok1 = d["random", "commit"][1] > 0 and share >= 0.5
    ok2 = any(d[o, "margin"][2] < 0 for o in SEED) and not any(d[o, "margin"][1] > 0 for o in SEED)
    fewer = 1 - g("random", "margin", "wrong_starts").mean() / g("random", "C", "wrong_starts").mean()
    md += ["", f"1 commit: loses {share:.0%} of the gain of C over B with a random order. Success rule met: {'yes' if ok1 else 'no'}.",
           f"2 margin: {fewer:.0%} fewer wrong starts with a random order. Success rule met: {'yes' if ok2 else 'no'}.",
           f"Contacts in {sum(r['contacts'] > 0 for r in rows)}, torque limit in {sum(r['limit_hits'] > 0 for r in rows)} of {len(rows)} runs."]
    (ROOT / "results/step9_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
