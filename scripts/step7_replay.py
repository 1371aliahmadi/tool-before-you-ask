"""Step 7: replay real hand movements against robots A, B and C. Real hand movements, SIMULATED robot. No work order.

    step7_replay.py develop     the 6 validation people
    step7_replay.py test        the 15 test people
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E, guess, real, reaches as R, scene
from toolhelper.belief import go_limit
from toolhelper.robot import Robot
from toolhelper.stats import fmt, mean_ci

ROOT = Path(__file__).parents[1]
SPLIT = json.load(open(ROOT / "results/step7_split.json"))
NAME = {"A": "A waits", "B": "B first guess", "C": "C belief and cost"}
COLOR = {"A": "#7f7f7f", "B": "#d95f02", "C": "#1b6ca8"}
_W = {}


def limit():
    c = json.load(open(ROOT / "results/step2_costs.json"))      # unchanged from step 2
    return go_limit(c["saved"], c["lost"])


def _init(holder):
    import torch
    torch.set_num_threads(1)
    _W["scene"] = scene.build(holder).compile()
    _W["net"] = {n: guess.load(ROOT / f"results/step7_gru_p{n}.pt") for n in (0, 10)}


def _job(job):
    move, track, args, tag = job
    out = E.run(Robot(_W["scene"]), move, track, np.full(4, 0.25), _W["net"][tag["people"]], E.Policy(**args))
    return {**tag, "person": move.person, "rec": move.rec, **out}


def movements(people):
    """Movements and their noisy tracks; after the recording the hand rests at the target. Also used by the video."""
    moves, rng = [m for m in real.load(people)[0] if not m.listed], np.random.default_rng(75)
    return moves, [real.track(m, rng, int(E.MAX_TIME * R.RATE) + 2) for m in moves]


def main(which):
    import multiprocessing as mp
    people = SPLIT["test"] if which == "test" else SPLIT["train"][10:]
    moves, tracks = movements(people)
    jobs = []
    for m, t in zip(moves, tracks):
        jobs += [(m, t, dict(kind="A"), dict(robot="A", people=0))]
        for p in (0, 10):
            jobs += [(m, t, dict(kind="B"), dict(robot="B", people=p)), (m, t, dict(kind="C", limit=limit()), dict(robot="C", people=p))]
    with mp.get_context("spawn").Pool(16, _init, (E.default_holder(),)) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    tag = "" if which == "test" else "_develop"
    E.write_csv(ROOT / f"results/step7_replay{tag}_raw.csv", rows)

    def by_person(key, robot, p):
        """Mean per person, then every person counts the same."""
        return np.array([np.nanmean([r[key] for r in rows if r["robot"] == robot and r["people"] == p and r["person"] == q]) for q in people])

    md = [f"{len(moves)} real movements of {len(people)} people, simulated robot, no work order. Means over people, 95% intervals over people.", "",
          "| robot | people in GRU training | time until the tool is there [s] | wrong tools fetched | wrong starts per run | smallest gap to the hand [m] | slowed by the safety rule [s] | runs completed |",
          "|---|---|---|---|---|---|---|---|"]
    T = {}
    for robot, p in (("A", 0), ("B", 0), ("C", 0), ("B", 10), ("C", 10)):
        g = [r for r in rows if r["robot"] == robot and r["people"] == p]
        T[robot, p] = by_person("time", robot, p)
        md.append(f"| {NAME[robot]} | {'-' if robot == 'A' else p} | {fmt(T[robot, p])} | {sum(r['wrong_fetch'] for r in g)} | "
                  f"{fmt(by_person('wrong_starts', robot, p))} | {min(r['min_gap'] for r in g):.3f} | {fmt(by_person('slowed', robot, p))} | {sum(r['ok'] for r in g)}/{len(g)} |")
    md += ["", "| paired difference [s] | 0 people | 10 people |", "|---|---|---|"]
    for a, b in (("A", "C"), ("B", "C"), ("A", "B")):
        md.append(f"| {a} - {b} | " + " | ".join(fmt(T[a, 0 if a == 'A' else p] - T[b, p]) for p in (0, 10)) + " |")
    md += ["", f"C goes if p > {limit():.2f}, the limit from step 2. Contacts with table, holder or hand in {sum(r['contacts'] > 0 for r in rows)} runs, "
           f"torque limit reached in {sum(r['limit_hits'] > 0 for r in rows)} runs, of {len(rows)}."]
    (ROOT / f"results/step7_replay{tag}_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if which == "test":
        plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(figsize=(6, 4))
        for q in range(len(people)):
            ax.plot(range(3), [T[r, 0][q] for r in "ABC"], color="#bbbbbb", lw=0.8, zorder=1)
        for k, r in enumerate("ABC"):
            m, lo, hi = mean_ci(T[r, 0])
            ax.errorbar(k, m, [[m - lo], [hi - m]], fmt="o", ms=9, capsize=5, color=COLOR[r], zorder=2)
        ax.set(xticks=range(3), xticklabels=[NAME[r] for r in "ABC"], ylabel="time until the tool is there [s]", xlim=(-0.4, 2.4),
               title="Real hand movements, simulated robot\n(grey lines: 15 test people)")
        fig.tight_layout()
        fig.savefig(ROOT / "figures/step7_robots.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
