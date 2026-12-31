"""Step 7: straight line and GRU on real hand movements of people the models never saw.
Small experiment 2: training movements of 0, 2, 5 and 10 people are mixed into the simulated ones.

    step7_guess.py develop      train, look only at the 6 validation people, choose the share of real movements
    step7_guess.py test         one look at the 15 test people
"""
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from toolhelper import guess, real, reaches as R
from toolhelper.stats import mean_ci, reliability

ROOT = Path(__file__).parents[1]
WORK = ROOT / "data/models"
STAGES, SEEDS, PEOPLE = (0.25, 0.5, 0.75), 5, (0, 2, 5, 10)
N_TRAIN, N_VAL = 40000, 4000
SPLIT = json.load(open(ROOT / "results/step7_split.json"))
POOL, VALID, TEST = SPLIT["train"][:10], SPLIT["train"][10:], SPLIT["test"]
SHARES = (0.1, 0.3, 0.5)


def feats(ms, tracks):
    return np.stack([guess.features(t, m.parts) for m, t in zip(ms, tracks)])


def labels(ms):
    return np.array([m.target for m in ms])


def train_all():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(exist_ok=True)
    tr, trk = real.make_set(N_TRAIN, 71)
    va, vtrk = real.make_set(N_VAL, 72)
    x, y, xv, yv = feats(tr, trk), labels(tr), feats(va, vtrk), labels(va)
    nll = lambda s: -np.mean([np.log(guess.line_probs(t, r.parts, s)[:, r.target] + 1e-9).mean() for r, t in zip(va, vtrk)])
    sig = np.geomspace(0.01, 0.3, 25)
    json.dump({"line_sigma": float(sig[np.argmin([nll(s) for s in sig])])}, open(ROOT / "results/step7_line.json", "w"))
    moves = [m for m in real.load(POOL)[0] if not m.listed]
    for s in range(SEEDS):
        order = np.random.default_rng(s).permutation(POOL)          # which 2 and which 5 people: another draw per seed
        for n in PEOPLE:
            for share in (SHARES if n else (0,)):
                xs, ys = x.copy(), y.copy()
                if n:           # same number of training tracks: real ones REPLACE a share of the simulated ones
                    k = int(share * N_TRAIN)
                    rm, rt = real.real_copies([m for m in moves if m.person in order[:n]], k, 100 + s)
                    xs[:k], ys[:k] = feats(rm, rt), labels(rm)
                m, log = guess.train_gru(xs, ys, xv, yv, s, dev, epochs=20)
                guess.save(m, WORK / f"p{n}_share{share}_s{s}.pt")
                print("seed", s, "people", n, "share", share, "val", round(min(log), 4), "T", round(float(m.temperature), 2), flush=True)


def predict(model, ms, tracks):
    """Belief at every frame, one track at a time (recordings have different lengths). No start or end time goes in."""
    out = []
    with torch.no_grad():
        for m, t in zip(ms, tracks):
            out.append(torch.softmax(model(torch.as_tensor(guess.features(t, m.parts))[None])[0][0].double(), -1).numpy())
    return out


def at_stage(m):
    """Frame index at 25, 50, 75% of the movement. Only here the start and end from hand speed are used: scoring."""
    return [int((m.onset + f * (m.arrive - m.onset)) * R.RATE) for f in STAGES]


def evaluate(models, ms, tracks, sigma):
    """rows: model, person, rec, target, listed, stage, guess, confidence, p_true"""
    rows = []
    probs = {"line": [guess.line_probs(t, m.parts, sigma) for m, t in zip(ms, tracks)]}
    probs.update({k: predict(v, ms, tracks) for k, v in models.items()})
    for name, ps in probs.items():
        for m, p in zip(ms, ps):
            for stage, f in zip(STAGES, at_stage(m)):
                q = p[f]
                rows.append(dict(model=name, person=m.person, rec=m.rec, target=m.target, listed=int(m.listed), stage=stage,
                                 guess=int(q.argmax()), confidence=round(float(q.max()), 4), p_true=round(float(q[m.target]), 4)))
    return rows


def per_person(rows, model, stage, listed=False):
    """Share of right guesses per person; every person counts the same."""
    g = {}
    for r in rows:
        if r["model"] == model and r["stage"] == stage and (listed or not r["listed"]):
            g.setdefault(r["person"], []).append(r["guess"] == r["target"])
    return {p: float(np.mean(v)) for p, v in sorted(g.items())}


def ece(rows, model, people):
    c = [(r["confidence"], r["guess"] == r["target"]) for p in people for r in rows if r["model"] == model and r["person"] == p and not r["listed"]]
    return reliability(*map(np.array, zip(*c)))


def ece_ci(rows, model):
    """Interval of the calibration error: whole people are drawn again, not movements."""
    by = {}
    for r in rows:
        if r["model"] == model and not r["listed"]:
            by.setdefault(r["person"], []).append((r["confidence"], r["guess"] == r["target"]))
    by = [np.array(v, float) for v in by.values()]
    rng = np.random.default_rng(0)
    draw = [reliability(*np.vstack([by[i] for i in rng.integers(len(by), size=len(by))]).T)[1] for _ in range(2000)]
    return reliability(*np.vstack(by).T)[1], *np.percentile(draw, [2.5, 97.5])


def develop():
    train_all()
    sigma = json.load(open(ROOT / "results/step7_line.json"))["line_sigma"]
    ms, _, _ = real.load(VALID)
    rng = np.random.default_rng(73)
    tracks = [real.track(m, rng) for m in ms]
    models = {f.stem: guess.load(f) for f in sorted(WORK.glob("p*.pt"))}
    rows = evaluate(models, ms, tracks, sigma)
    out = {"line_sigma": sigma, "validation_people": VALID, "right": {}, "ece": {}, "log_loss": {}}
    out["right"]["line"] = [np.mean(list(per_person(rows, "line", s).values())) for s in STAGES]
    for n in PEOPLE:
        for sh in (SHARES if n else (0,)):
            names = [f"p{n}_share{sh}_s{s}" for s in range(SEEDS)]
            key = f"{n} people, share {sh}"
            out["right"][key] = [round(float(np.mean([np.mean(list(per_person(rows, k, s).values())) for k in names])), 4) for s in STAGES]
            out["ece"][key] = round(float(np.mean([ece(rows, k, VALID)[1] for k in names])), 4)
            out["log_loss"][key] = round(float(-np.mean([np.log(max(r["p_true"], 1e-4)) for r in rows if r["model"] in names and not r["listed"]])), 4)
    # rule: the share with the lowest log loss, mean over 2, 5 and 10 people
    loss = {sh: float(np.mean([out["log_loss"][f"{n} people, share {sh}"] for n in PEOPLE[1:]])) for sh in SHARES}
    out["share"] = min(loss, key=loss.get)
    json.dump(out, open(ROOT / "results/step7_develop.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    guess.save(models["p0_share0_s0"], ROOT / "results/step7_gru_p0.pt")
    guess.save(models[f"p10_share{out['share']}_s0"], ROOT / "results/step7_gru_p10.pt")


def test():
    dev = json.load(open(ROOT / "results/step7_develop.json"))
    sigma, share = dev["line_sigma"], dev["share"]
    ms, dropped, info = real.load(TEST)
    rng = np.random.default_rng(74)
    tracks = [real.track(m, rng) for m in ms]
    names = {n: [f"p{n}_share{share if n else 0}_s{s}" for s in range(SEEDS)] for n in PEOPLE}
    models = {k: guess.load(WORK / f"{k}.pt") for v in names.values() for k in v}
    rows = evaluate(models, ms, tracks, sigma)
    with gzip.open(ROOT / "results/step7_raw.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    _, d2, i2 = real.load(SPLIT["train"])
    with open(ROOT / "results/step7_dropped.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["group", "person", "rec", "target", "why"])
        w.writeheader()
        w.writerows([dict(group="test", **d) for d in dropped] + [dict(group="train", **d) for d in d2])

    main_gru, summary = names[0][0], {"share": share, "line_sigma": sigma}
    pc = lambda v: "{:.1%} [{:.1%}, {:.1%}]".format(*v)
    dp = lambda v: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in v))
    acc = lambda k, s, **kw: np.array(list(per_person(rows, k, s, **kw).values()))
    n_used = sum(not m.listed for m in ms)
    md = [f"Test: {len(TEST)} people, {n_used} real movements. Means over people, 95% intervals over people. GRU trained on simulated reaches only.", "",
          "| model | 25% | 50% | 75% | calibration error |", "|---|---|---|---|---|"]
    for name, k in (("straight line", "line"), ("GRU", main_gru)):
        cis = [mean_ci(acc(k, s)) for s in STAGES]
        e = ece_ci(rows, k)
        md.append(f"| {name} | " + " | ".join(map(pc, cis)) + " | {:.3f} [{:.3f}, {:.3f}] |".format(*e))
        summary[name] = {"right": cis, "ece": e}
    d = [mean_ci(acc(main_gru, s) - acc("line", s)) for s in STAGES]
    summary["GRU minus line"] = d
    md.append("| GRU minus line (paired, points) | " + " | ".join(map(dp, d)) + " | |")
    for name, k in (("straight line", "line"), ("GRU", main_gru)):
        low = [min(per_person(rows, k, s).items(), key=lambda v: v[1]) for s in STAGES]
        summary[name]["worst person"] = low
        md.append(f"| worst person, {name} | " + " | ".join(f"{v:.1%} (person {p})" if v < 1 else "100% (everyone)" for p, v in low) + " | |")
    for name, k in (("straight line", "line"), ("GRU", main_gru)):
        md.append(f"| {name}, with the movements on the authors' list | " + " | ".join(pc(mean_ci(acc(k, s, listed=True))) for s in STAGES) + " | |")
    md += ["", "Mean of 5 training seeds. With real movements, they replace "
           f"{share:.0%} of the {N_TRAIN} simulated training tracks (each copy with fresh noise).", "",
           "| people in training | 25% | 50% | 75% | calibration error | change at 50% against 0 people (paired, points) |", "|---|---|---|---|---|---|"]
    base = {s: np.mean([acc(k, s) for k in names[0]], 0) for s in STAGES}
    curve = {}
    for n in PEOPLE:
        a = {s: np.mean([acc(k, s) for k in names[n]], 0) for s in STAGES}
        curve[n] = [mean_ci(a[s]) for s in STAGES]
        e = [ece(rows, k, TEST)[1] for k in names[n]]
        diff = [mean_ci(a[s] - base[s]) for s in STAGES]
        summary[f"{n} people"] = {"right": curve[n], "ece per seed": e, "change": diff,
                                  "50% per seed": [float(acc(k, 0.5).mean()) for k in names[n]]}
        md.append(f"| {n} | " + " | ".join(map(pc, curve[n])) + f" | {np.mean(e):.3f} | " + (dp(diff[1]) if n else "") + " |")
    tot = sum(i["moves"] for i in info), sum(i["moves"] for i in i2)
    ct, cr = Counter(d["why"] for d in dropped), Counter(d["why"] for d in d2)
    md += ["", "| dropped, and why | test people | training people |", "|---|---|---|", f"| movements to targets 4 to 7 | {tot[0]} | {tot[1]} |"]
    md += [f"| {w} | {ct[w]} | {cr[w]} |" for w in sorted(set(ct) | set(cr) | {"gap longer than 0.1 s"})]
    md += [f"| used | {n_used} | {tot[1] - len(d2)} |",
           f"| missing samples we had to fill | {sum(i['filled_samples'] for i in info)} | {sum(i['filled_samples'] for i in i2)} |",
           f"| worst frame error after lining up [mm] | {1000 * max(i['frame_error'] for i in info):.1f} | {1000 * max(i['frame_error'] for i in i2):.1f} |"]
    dur = [m.arrive - m.onset for m in ms if not m.listed]
    summary["movement time 5, 50, 95%"] = list(np.percentile(dur, [5, 50, 95]))
    summary["dropped"] = {"test": ct, "train": cr, "moves": tot}
    (ROOT / "results/step7_table.md").write_text("\n".join(md) + "\n")
    json.dump(summary, open(ROOT / "results/step7_summary.json", "w"), indent=1)
    print("\n".join(md), "\nmovement time", summary["movement time 5, 50, 95%"])

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    x = [25, 50, 75]
    for name, k, c in (("straight line", "line", "#d95f02"), ("GRU, simulated training only", main_gru, "#1b6ca8")):
        for v in np.array([acc(k, s) for s in STAGES]).T:
            ax[0].plot(x, 100 * v, color=c, lw=0.6, alpha=0.35)
        ax[0].plot(x, [100 * acc(k, s).mean() for s in STAGES], "o-", color=c, lw=2.5, label=name)
        rel = ece(rows, k, TEST)[0]
        ax[1].plot([r[0] for r in rel], [r[1] for r in rel], "o-", color=c, label=name)
    ax[1].plot([0, 1], [0, 1], "k:", lw=1)
    for j, s in enumerate(STAGES):
        y = 100 * np.array([curve[n][j] for n in PEOPLE])
        ax[2].errorbar(PEOPLE, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="o-", capsize=3,
                       color=("#9ecae1", "#4292c6", "#08306b")[j], label=f"after {s:.0%} of the movement")
    ax[0].set(xlabel="share of the movement seen [%]", ylabel="right target guessed [%]", ylim=(0, 102), xticks=x, title="15 test people (thin lines: one person)")
    ax[1].set(xlabel="how sure the model is", ylabel="how often it is right", title="Calibration (dotted = perfect)")
    ax[2].set(xlabel="people whose movements were in the training", ylabel="right target guessed [%]", ylim=(0, 102), xticks=PEOPLE, title="Does real data help?")
    ax[0].legend(frameon=False, loc="lower right")
    ax[2].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/step7_real.png", dpi=150)


if __name__ == "__main__":
    {"develop": develop, "test": test}[sys.argv[1]]()
