"""Step 2: how much time does a right early start save, and how much does a wrong one cost?

Same reach three times: wait for the arrival / start the right tool early / start a wrong tool early.
The early start happens after 25, 50 or 75% of the reach. No change of mind here. These reaches are
used only to set the decision rule, never to test the robots.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E, reaches as R, scene
from toolhelper.belief import go_limit
from toolhelper.robot import Robot
from toolhelper.stats import mean_ci

ROOT = Path(__file__).parents[1]


class Forced(E.Policy):
    """Starts tool `tool` at time `at`, whatever the belief says."""

    def __init__(self, tool, at):
        super().__init__("A")
        self.tool, self.at, self.frame = tool, at, -1

    def act(self, robot, belief, moving, arrived):
        self.frame += 1
        if arrived is not None:
            robot.fetch(arrived)
        elif self.frame / R.RATE >= self.at and robot.goal is None:
            robot.fetch(self.tool)


def job(args):
    reach, track, tool, share, tag = args
    at = np.inf if share is None else reach.onset + share * (reach.arrive - reach.onset)
    out = E.run(Robot(E._W["scene"]), reach, track, np.full(4, .25), E._W["model"], Forced(tool, at))
    return {**tag, **out}


def main():
    import multiprocessing as mp
    rng, jobs, n = np.random.default_rng(100), [], 0
    while n < 80:                                   # 20 reaches per part
        r = R.sample_reach(rng, n % 4)
        if np.isfinite(r.t_switch):
            continue
        tr = E.long_track(r, rng)
        jobs.append((r, tr, 0, None, dict(reach=n, share=1.0, tool=-1)))
        for share in (0.25, 0.5, 0.75):
            for tool in range(4):
                jobs.append((r, tr, tool, share, dict(reach=n, share=share, tool=tool)))
        n += 1
    with mp.get_context("spawn").Pool(16, E._init, (E.default_holder(),)) as pool:
        rows = pool.map(job, jobs, chunksize=4)
    E.write_csv(ROOT / "results/step2_raw.csv", rows)
    assert all(r["ok"] for r in rows), "some runs did not bring the right tool"
    base = {r["reach"]: r["time"] for r in rows if r["tool"] == -1}
    out = {"wait_time": float(np.mean(list(base.values())))}
    print("| start after | saved by a right start [s] | lost by a wrong start [s] | go if p > |\n|---|---|---|---|")
    for share in (0.25, 0.5, 0.75):
        saved = [base[r["reach"]] - r["time"] for r in rows if r["share"] == share and r["tool"] == r["target"]]
        by_reach = [np.mean([r["time"] - base[r["reach"]] for r in rows
                             if r["share"] == share and r["reach"] == k and r["tool"] != r["target"]]) for k in base]
        s, l = mean_ci(saved), mean_ci(by_reach)
        out[str(share)] = dict(saved=s[0], lost=l[0], limit=go_limit(s[0], l[0]))
        print("| {:.0%} | {:.2f} [{:.2f}, {:.2f}] | {:.2f} [{:.2f}, {:.2f}] | {:.2f} |".format(share, *s, *l, go_limit(s[0], l[0])))
    out.update(saved=out["0.5"]["saved"], lost=out["0.5"]["lost"], limit=out["0.5"]["limit"])     # used from now on
    json.dump(out, open(ROOT / "results/step2_costs.json", "w"), indent=1)
    print("waiting robot:", round(out["wait_time"], 2), "s; torque limit hits:", sum(r["limit_hits"] for r in rows),
          "contacts:", sum(r["contacts"] for r in rows), "max joint error [rad]:", max(r["max_error"] for r in rows),
          "smallest gap [m]:", round(min(r["min_gap"] for r in rows), 3))


if __name__ == "__main__":
    main()
