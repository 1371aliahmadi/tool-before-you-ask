"""Step 1: train the GRU, compare it with the straight line and the work order, check calibration."""
import csv
import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import guess, reaches as R
from toolhelper.belief import bayes
from toolhelper.stats import mean_ci, reliability

ROOT = Path(__file__).parents[1]
STAGES = (0.25, 0.5, 0.75)
N_TRAIN, N_VAL, N_TEST, SEEDS = 40000, 4000, 2000, 5


def feats(rs, tracks):
    return np.stack([guess.features(t, r.parts) for r, t in zip(rs, tracks)])


def targets(rs):
    return np.array([r.target for r in rs])


def stage_frames(r):
    return [int((r.onset + f * (r.arrive - r.onset)) * R.RATE) for f in STAGES]


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, trk = R.make_set(N_TRAIN, 1)
    va, vtrk = R.make_set(N_VAL, 2)
    xv, yv = feats(va, vtrk), targets(va)
    x, y = feats(tr, trk), targets(tr)
    models = []
    for s in range(SEEDS):
        m, log = guess.train_gru(x, y, xv, yv, s, dev)
        print("seed", s, "val loss", round(min(log), 4), "temperature", round(float(m.temperature), 2))
        models.append(m.eval())
    guess.save(models[0], ROOT / "results/gru.pt")          # seed 0 is used later, chosen before testing

    # width of the straight-line model, fitted on the same validation data
    def nll(sig):
        return -np.mean([np.log(guess.line_probs(t, r.parts, sig)[:, r.target] + 1e-9).mean()
                         for r, t in zip(va, vtrk)])
    sigmas = np.geomspace(0.01, 0.3, 25)
    sigma = float(sigmas[np.argmin([nll(s) for s in sigmas])])
    json.dump({"line_sigma": sigma}, open(ROOT / "results/line.json", "w"))
    print("line sigma", sigma)

    rows, curves, summary = [], {}, {"line_sigma": sigma, "device": dev}
    for kind in ("fixed", "random"):
        prev, tgt = R.sample_tasks(kind, N_TEST, seed=30)
        order = R.learn_order(kind, seed=11)
        rs, tracks = R.make_set(N_TEST, 32 if kind == "fixed" else 33, tgt)
        X = torch.as_tensor(feats(rs, tracks))
        with torch.no_grad():
            gru = [torch.softmax(m(X)[0].double(), -1).numpy() for m in models]
        line = np.stack([guess.line_probs(t, r.parts, sigma) for r, t in zip(rs, tracks)])
        prior = np.repeat(order[prev][:, None], line.shape[1], 1)
        probs = {"order only": prior, "line": line, "line + order": bayes(prior, line)}
        for s, g in enumerate(gru):
            probs[f"gru s{s}"], probs[f"gru + order s{s}"] = g, bayes(prior, g)
        fr = np.array([stage_frames(r) for r in rs])
        changed = np.array([np.isfinite(r.t_switch) for r in rs])
        for name, p in probs.items():
            for k, stage in enumerate(STAGES):
                pk = p[np.arange(N_TEST), fr[:, k]]
                for i in range(N_TEST):
                    rows.append([kind, name, stage, i, tgt[i], int(changed[i]), int(pk[i].argmax()),
                                 round(pk[i].max(), 4)])
            pk = p[np.arange(N_TEST)[:, None], fr].reshape(-1, 4)
            curves[kind, name] = reliability(pk.max(1), pk.argmax(1) == np.repeat(tgt, 3))
    with gzip.open(ROOT / "results/step1_raw.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow("order model stage reach target changed_mind guess confidence".split())
        w.writerows(rows)

    # tables
    a = np.array([(r[0], r[1], r[2], r[5], r[4] == r[6]) for r in rows],
                 dtype=[("o", "U8"), ("m", "U16"), ("s", float), ("c", int), ("ok", float)])
    pick = lambda o, m, s: a[(a["o"] == o) & (a["m"] == m) & (a["s"] == s)]
    md = ["| work order | model | 25% | 50% | 75% | calibration error |", "|---|---|---|---|---|---|"]
    for o in ("fixed", "random"):
        for m in ("order only", "line", "gru s0", "line + order", "gru + order s0"):
            cells = ["{:.1%} [{:.1%}, {:.1%}]".format(*mean_ci(pick(o, m, s)["ok"])) for s in STAGES]
            md.append(f"| {o} | {m.replace(' s0', '')} | " + " | ".join(cells) + f" | {curves[o, m][1]:.3f} |")
            summary[f"{o}/{m}"] = {"acc": [float(pick(o, m, s)["ok"].mean()) for s in STAGES],
                                   "acc_no_change": [float(pick(o, m, s)["ok"][pick(o, m, s)["c"] == 0].mean()) for s in STAGES],
                                   "acc_changed": [float(pick(o, m, s)["ok"][pick(o, m, s)["c"] == 1].mean()) for s in STAGES],
                                   "ece": curves[o, m][1]}
        d = [mean_ci(pick(o, "gru s0", s)["ok"] - pick(o, "line", s)["ok"]) for s in STAGES]
        summary[f"{o}/gru minus line"] = d
        summary[f"{o}/gru acc per seed"] = [[float(pick(o, f"gru s{k}", s)["ok"].mean()) for s in STAGES] for k in range(SEEDS)]
        md.append(f"| {o} | GRU minus line (paired) | " + " | ".join("{:+.1%} [{:+.1%}, {:+.1%}]".format(*v) for v in d) + " | |")
    (ROOT / "results/step1_table.md").write_text("\n".join(md) + "\n")
    json.dump(summary, open(ROOT / "results/step1_summary.json", "w"), indent=1)
    print("\n".join(md))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for m, c in (("order only", "#999999"), ("line", "#d95f02"), ("gru s0", "#1b6ca8"), ("gru + order s0", "#1b9e77")):
        ax[0].plot([25, 50, 75], [100 * v for v in summary[f"fixed/{m}"]["acc"]], "o-", color=c, label=m.replace(" s0", ""))
        rel = curves["fixed", m][0]
        ax[1].plot([r[0] for r in rel], [r[1] for r in rel], "o-", color=c, label=m.replace(" s0", ""))
    ax[1].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(xlabel="share of the reach seen [%]", ylabel="right part guessed [%]", ylim=(0, 100), title="Fixed work order")
    ax[1].set(xlabel="how sure the model is", ylabel="how often it is right", title="Calibration (dotted = perfect)")
    ax[0].legend(frameon=False)
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/step1_guess.png", dpi=150)


if __name__ == "__main__":
    main()
