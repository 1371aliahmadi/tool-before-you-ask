"""Step 9a: where does robot C lose time? Uses only the raw results of step 3 and the measured fetch time."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E, scene
from toolhelper.robot import Robot
from toolhelper.stats import fmt

ROOT = Path(__file__).parents[1]
rows = [r for r in csv.DictReader(open(ROOT / "results/step3_raw.csv")) if r["factor"] == "1"]
g = lambda o, k, key: np.array([float(r[key]) for r in rows if r["order"] == o and r["robot"] == k])
robot = Robot(scene.build(E.default_holder()).compile())
fetch = []
for i in range(4):
    robot.reset(); robot.fetch(i)
    while not robot.done:
        robot.step()
    fetch.append(robot.d.time)
fetch = np.array(fetch)
print("undisturbed fetch time per tool [s]:", fetch.round(2), "mean", fetch.mean().round(2))
for o in ("fixed", "random"):
    t, start, ch = g(o, "C", "time"), g(o, "C", "start"), g(o, "C", "changed") == 1
    best = start + fetch[g(o, "C", "target").astype(int)]       # right tool from the first start on
    n = g(o, "C", "wrong_starts")
    print(f"\n{o} order, robot C")
    print("  first start after hand onset [s]:", fmt(start), "| first goal right:", (g(o, 'C', 'first_goal') == g(o, 'C', 'target')).mean())
    print("  lost against 'right tool from the first start' [s]:", fmt(t - best))
    print("  changed mind: n", ch.sum(), "time", fmt(t[ch]), "lost", fmt((t - best)[ch]))
    print("  no change:    n", (~ch).sum(), "time", fmt(t[~ch]), "lost", fmt((t - best)[~ch]))
    print("  runs with 0 / 1 / 2+ wrong starts:", (n == 0).sum(), (n == 1).sum(), (n >= 2).sum(),
          "| lost in each [s]:", [round(float((t - best)[m].mean()), 2) for m in (n == 0, n == 1, n >= 2) if m.any()])
    print("  waiting after arrival [s]:", fmt(g(o, "C", "wait")), "| slowed by the safety rule [s]:", fmt(g(o, "C", "slowed")),
          "A slowed", fmt(g(o, "A", "slowed")))
