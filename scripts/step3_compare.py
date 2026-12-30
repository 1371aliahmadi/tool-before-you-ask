"""Step 3: robots A (wait), B (first guess) and C (belief and cost) on the same reaches.
Small experiment 1: the cost of a wrong start is varied from 0.25 to 4 times the measured one."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E
from toolhelper.belief import go_limit
from toolhelper.stats import fmt, mean_ci

ROOT = Path(__file__).parents[1]
N, SEED = 100, {"fixed": 1000, "random": 2000}
FACTORS = (0.25, 0.5, 1, 2, 4)
COLOR = {"A": "#7f7f7f", "B": "#d95f02", "C": "#1b6ca8"}
NAME = {"A": "A waits", "B": "B first guess", "C": "C belief and cost"}


def col(rows, key, **where):
    return np.array([r[key] for r in rows if all(r[k] == v for k, v in where.items())], float)


def main():
    c = json.load(open(ROOT / "results/step2_costs.json"))
    S, L = c["saved"], c["lost"]
    jobs = []
    for order in ("fixed", "random"):
        reaches, tracks, priors = E.make_runs(order, N, SEED[order])
        for i in range(N):
            for robot in "AB":
                jobs.append((reaches[i], tracks[i], priors[i], dict(kind=robot), dict(order=order, robot=robot, factor=1, run=i), None))
            for f in FACTORS:
                jobs.append((reaches[i], tracks[i], priors[i], dict(kind="C", limit=go_limit(S, f * L)),
                             dict(order=order, robot="C", factor=f, run=i), None))
    rows = E.run_all(jobs, E.default_holder())
    E.write_csv(ROOT / "results/step3_raw.csv", rows)

    md = ["| work order | robot | time until tool is there [s] | person waits [s] | wrong tools fetched (100 runs) | wrong starts per run | smallest gap to hand [m] | runs completed |",
          "|---|---|---|---|---|---|---|---|"]
    for o in ("fixed", "random"):
        for r in "ABC":
            g = lambda k: col(rows, k, order=o, robot=r, factor=1)
            md.append(f"| {o} | {NAME[r]} | {fmt(g('time'))} | {fmt(g('wait'))} | {int(g('wrong_fetch').sum())} | "
                      f"{fmt(g('wrong_starts'))} | {g('min_gap').min():.3f} (mean {g('min_gap').mean():.3f}) | {int(g('ok').sum())}/{N} |")
        t = {r: col(rows, "time", order=o, robot=r, factor=1) for r in "ABC"}
        md.append(f"| {o} | paired: A - C | {fmt(t['A'] - t['C'])} | | | | | |")
        md.append(f"| {o} | paired: B - C | {fmt(t['B'] - t['C'])} | | | | | |")
    md += ["", f"Decision rule of C: saved {S:.2f} s, lost {L:.2f} s, go if p > {go_limit(S, L):.2f}.",
           f"Torque limit reached in {int(sum(r['limit_hits'] > 0 for r in rows))} runs, contact with table, holder or hand in "
           f"{int(sum(r['contacts'] > 0 for r in rows))} runs, of {len(rows)}."]

    # experiment 1: a run with a wrong start that ended later than waiting would have, gets its loss times `factor`.
    # This is the same loss as in the decision rule: time compared with robot A on the same reach.
    md += ["", "| work order | factor | C goes if p > | A [s] | B [s] | C [s] | A - C paired [s] | runs where C lost time |",
           "|---|---|---|---|---|---|---|---|"]
    curve = {}
    for o in ("fixed", "random"):
        base = col(rows, "time", order=o, robot="A", factor=1)
        extra = {}
        for f in FACTORS:
            cell = {}
            for r in "ABC":
                w = dict(order=o, robot=r, factor=f if r == "C" else 1)
                d = col(rows, "time", **w) - base
                lost = (d > 0) & (col(rows, "wrong_starts", **w) > 0)
                cell[r] = base + np.where(lost, f * d, d)
                curve[o, r, f] = mean_ci(cell[r])
                extra[r] = (d, lost)
            md.append(f"| {o} | {f} | {go_limit(S, f * L):.2f} | " + " | ".join(fmt(cell[r]) for r in "ABC") +
                      f" | {fmt(base - cell['C'])} | {int(extra['C'][1].sum())} |")
        d, lost = extra["B"]
        md.append(f"| {o} | {-d[~lost].sum() / d[lost].sum():.1f} | | A and B equal here | | | | |")
    (ROOT / "results/step3_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for j, (key, lab) in enumerate((("time", "time until the tool is there [s]"), ("wrong_fetch", "wrong tools fetched per run"),
                                    ("min_gap", "smallest gap to the hand [m]"))):
        for k, r in enumerate("ABC"):
            for x0, o in enumerate(("fixed", "random")):
                m, lo, hi = mean_ci(col(rows, key, order=o, robot=r, factor=1))
                x = x0 + (k - 1) * 0.26
                ax[j].bar(x, m, 0.24, color=COLOR[r], label=NAME[r] if x0 == 0 else None)
                ax[j].errorbar(x, m, [[m - lo], [hi - m]], color="black", capsize=3, lw=1)
        ax[j].set(xticks=[0, 1], xticklabels=["fixed work order", "random work order"], ylabel=lab)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(ROOT / "figures/step3_robots.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for j, o in enumerate(("fixed", "random")):
        for r in "ABC":
            y = np.array([curve[o, r, f] for f in FACTORS])
            ax[j].plot(FACTORS, y[:, 0], "o-", color=COLOR[r], label=NAME[r])
            ax[j].fill_between(FACTORS, y[:, 1], y[:, 2], color=COLOR[r], alpha=0.15, lw=0)
        ax[j].set(xscale="log", title=f"{o} work order", xlabel="cost of a wrong start (1 = measured)")
        ax[j].set_xticks(FACTORS, [str(f) for f in FACTORS])
        ax[j].minorticks_off()
    ax[0].set_ylabel("time, losses scaled [s]")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/step3_cost.png", dpi=150)


if __name__ == "__main__":
    main()
