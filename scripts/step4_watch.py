"""Step 4: the robot gets the tool positions from the simulated RGB-D camera instead of the truth.
Same 100 reaches as step 3; tools in random slot order, holder moved a little in every run."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import episode as E, perception as V, scene
from toolhelper.belief import go_limit
from toolhelper.robot import Robot
from toolhelper.stats import fmt

ROOT = Path(__file__).parents[1]
N, SEED, NOISES = 100, {"fixed": 1000, "random": 2000}, (0.0, 1.0, 2.0)


def main():
    c = json.load(open(ROOT / "results/step2_costs.json"))
    limit = go_limit(c["saved"], c["lost"])
    model = scene.build(E.default_holder()).compile()
    cam, robot = V.Camera(model), Robot(model)
    jobs, err_rows = [], []
    for order in ("fixed", "random"):
        reaches, tracks, priors = E.make_runs(order, N, SEED[order])
        rng = np.random.default_rng(SEED[order] + 7)
        for i in range(N):
            true = V.random_layout(rng)
            robot.true_xy = true
            robot.reset()
            mujoco.mj_forward(model, robot.d)
            believed = {"truth": true}
            for noise in NOISES:
                img = cam.shoot(robot.d, noise, np.random.default_rng([SEED[order], i, int(noise * 10)]))
                found = V.find_tools(model, *img[:2], cam.K, img[2])
                xy = np.array([found[k][:2] if k in found else scene.SLOTS[k] for k in range(4)])   # not found: old slot
                for k in range(4):
                    e = found[k][:2] - true[k] if k in found else [np.nan, np.nan]
                    err_rows.append(dict(order=order, run=i, noise=noise, tool=scene.TOOLS[k], found=int(k in found),
                                         err_x=float(e[0]), err_y=float(e[1])))
                believed[f"camera, noise x{noise:g}"] = xy
                if order == "fixed" and i == 0 and noise == 1:
                    import imageio
                    d8 = (255 * np.clip((img[1] - 0.4) / 0.8, 0, 1)).astype(np.uint8)
                    imageio.imwrite(ROOT / "figures/step4_camera.png", np.hstack([img[0], np.repeat(d8[..., None], 3, 2)]))
            for src, xy in believed.items():
                for kind in "ABC":
                    jobs.append((reaches[i], tracks[i], priors[i], dict(kind=kind, limit=limit),
                                 dict(order=order, robot=kind, source=src, run=i), (xy, true)))
    E.write_csv(ROOT / "results/step4_errors.csv", err_rows)
    rows = E.run_all(jobs, E.default_holder())
    E.write_csv(ROOT / "results/step4_raw.csv", rows)

    md = ["| depth noise | tools found | position error, mean [mm] | 95% of errors below [mm] |", "|---|---|---|---|"]
    for n in NOISES:
        q = [r for r in err_rows if r["noise"] == n]
        e = np.array([np.hypot(r["err_x"], r["err_y"]) for r in q]) * 1000
        md.append(f"| x{n:g} | {sum(r['found'] for r in q)}/{len(q)} | {np.nanmean(e):.1f} | {np.nanpercentile(e, 95):.1f} |")
    md += ["", "| work order | robot | tool positions from | right tool brought | time until tool is there [s] | extra time, same runs [s] |", "|---|---|---|---|---|---|"]
    for o in ("fixed", "random"):
        for k in "ABC":
            get = lambda s, key: np.array([r[key] for r in rows if (r["order"], r["robot"], r["source"]) == (o, k, s)], float)
            base = get("truth", "time")
            for s in ["truth"] + [f"camera, noise x{n:g}" for n in NOISES]:
                t = get(s, "time")
                both = ~np.isnan(t) & ~np.isnan(base)
                md.append(f"| {o} | {k} | {s} | {int(get(s, 'ok').sum())}/{N} | {fmt(t[~np.isnan(t)])} | "
                          + ("" if s == "truth" else fmt((t - base)[both], 3)) + " |")
    md += ["", f"Contacts in {sum(r['contacts'] > 0 for r in rows)} and torque limit in {sum(r['limit_hits'] > 0 for r in rows)} of {len(rows)} runs."]
    (ROOT / "results/step4_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
