"""Real hand movements from a public data set, brought into our scene, and simulated reaches with the same layout.

Data: Sziburis, Blex, Glasmachers, Iossifidis, "Ruhr Hand Motion Catalog", https://doi.org/10.17605/OSF.IO/J3QC8, CC BY 4.0.
We use the exported optical files ("measurement"), right hand: two markers on a small object the hand carries, 250 Hz.
Not "processed" (filtered forwards and backwards in time) and not "rotated" (turned so that all targets lie on one axis).
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import reaches as R

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data/ruhr"
HZ = 250
TARGETS = (4, 5, 6, 7)              # target 4 is on the person's left = part 0
ANCHORS = (1, 2, 3, 8, 9)           # only used to line up the coordinate frames, never to train or test
MAX_HOLD = 25                       # longest gap that may be filled [samples] = 0.1 s
START_SCENE = np.array([1.10, 0.0])                 # start circle in our scene; the outer parts are then at x = 0.89
MID = np.radians(180 - 22.5 * 4.5)                  # direction of the middle of targets 4 to 7 in the data


def ring(t):
    """Planned place of target t in the data frame [m]: half circle, 25 cm, target 1 left, 9 right."""
    a = np.radians(180 - 22.5 * (np.asarray(t, float) - 1))
    return 0.25 * np.stack([np.cos(a), np.sin(a), 0 * a], -1)


def to_scene(p):
    """Data frame -> scene: only turned and moved, NOT scaled. Forward for the person becomes -x (towards the robot)."""
    a = np.pi - MID
    c, s = np.cos(a), np.sin(a)
    p = np.asarray(p, float)
    return np.concatenate([p[..., :2] @ np.array([[c, s], [-s, c]]) + START_SCENE, p[..., 2:] + 0.05], -1)


# ---- reading ------------------------------------------------------------------------------------------
def hold(x):
    """Fill missing samples with the last seen value: uses only the past. Returns (filled, longest gap)."""
    x, longest, run, last = x.copy(), 0, 0, -2
    for i in np.where(np.isnan(x).any(1))[0]:
        run = run + 1 if i - 1 == last else 1
        last, longest = i, max(longest, run)
        if i:
            x[i] = x[i - 1]
    return x, longest


def read_csv(path):
    """Middle of the two markers [m], (n, 3), missing samples as nan."""
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    num = lambda s: float(s) if s.strip() not in ("", "nan", "NaN") else np.nan
    a = np.array([[num(v) for v in (r + [""] * 7)[1:7]] for r in rows])
    return (a[:, :3] + a[:, 3:]) / 2000


def excluded():
    """Movements the authors tell users to disregard (right hand, optical): {(person, target, n-th try)}."""
    part = (DATA / "ExcludedTrials.txt").read_text().split("### RIGHT HAND, OPTICAL")[1].split("### RIGHT HAND, IMU")[0]
    return {tuple(map(int, m)) for m in re.findall(r"^\((\d+), (\d+), (\d+)\)", part, re.M)}


def rigid(a, b):
    """Rotation and shift (no scale) that bring points a onto points b (Kabsch)."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    return r, cb - r @ ca


# ---- movement start and end: ONLY for scoring --------------------------------------------------------
def segment(p):
    """(start time, end time) of the main movement, from hand speed. Looks into the future, so it must never reach a model."""
    from scipy.signal import butter, filtfilt
    b, a = butter(2, 7 / (HZ / 2))
    v = np.linalg.norm(np.gradient(filtfilt(b, a, p[:, :2], axis=0), 1 / HZ, axis=0), axis=1)
    fast = np.concatenate([[0], (v > 0.05).astype(int), [0]])
    on, off = np.where(np.diff(fast) == 1)[0], np.where(np.diff(fast) == -1)[0] - 1
    parts = []
    for i, j in zip(on, off):                       # stops shorter than 0.1 s belong to the movement
        if parts and i - parts[-1][1] < 0.1 * HZ:
            parts[-1][1] = j
        else:
            parts.append([i, j])
    if not parts:
        return None
    i, j = max(parts, key=lambda s: np.linalg.norm(p[s[1], :2] - p[s[0], :2]))
    return i / HZ, j / HZ


@dataclass
class Move:
    """One real movement in scene coordinates. Has the fields of reaches.Reach that the simulation reads."""
    person: int
    rec: int
    path: np.ndarray            # (n, 3) at 250 Hz
    parts: np.ndarray           # (4, 2)
    target: int                 # 0..3
    onset: float                # for scoring only
    arrive: float               # for scoring only
    listed: bool                # on the authors' list of movements to disregard
    t_switch: float = np.inf

    def xyz(self, t):
        """Latest sample at time t (never a later one); after the recording the hand stays where it is."""
        i = np.minimum((np.asarray(t) * HZ + 1e-6).astype(int), len(self.path) - 1)
        return self.path[i]

    def xy(self, t):
        return self.xyz(t)[..., :2]


def load_person(p, listed):
    """All usable movements to targets 4 to 7 in the data frame, and the reason for every dropped one."""
    d = DATA / f"Output/measurement/{p}/R"
    order = [int(x) for x in (d / f"{p}_R_targets.txt").read_text().split()]
    raw = [read_csv(d / f"V/{p}_R_V_rec{i}.csv") for i in range(len(order))]
    good = [i for i, x in enumerate(raw) if not np.isnan(x).any()]
    # line up this person's frame: start place and the targets we never test on
    first = np.median([raw[i][:20].mean(0) for i in good], 0)
    ends = [np.median([raw[i][-20:].mean(0) for i in good if order[i] == t], 0) for t in ANCHORS]
    want = np.vstack([[0, 0, 0], ring(ANCHORS)])
    r, s = rigid(np.vstack([first, ends]), want)
    fit = float(np.linalg.norm(np.vstack([first, ends]) @ r.T + s - want, axis=1).max())
    out, dropped, count, filled = [], [], {}, 0
    for i, t in enumerate(order):
        n = count[t] = count.get(t, -1) + 1
        if t not in TARGETS:
            continue
        x, gap = hold(raw[i])
        filled += int(np.isnan(raw[i]).any(1).sum())
        why = None
        if gap > MAX_HOLD or np.isnan(x).any():
            why = "gap longer than 0.1 s"
        else:
            x = x @ r.T + s
            seg = segment(x)
            if np.linalg.norm(x[0, :2]) > 0.03:
                why = "object not at the start when the recording begins"
            elif seg is None or np.linalg.norm(x[int(seg[0] * HZ), :2]) > 0.03:
                why = "main movement does not begin at the start"
            elif np.linalg.norm(x[int(seg[1] * HZ), :2] - ring(t)[:2]) > 0.06:
                why = "main movement does not end in the target circle"
        if why is None and (p, t, n) in listed:
            why = "on the authors' list"
        if why:
            dropped.append(dict(person=p, rec=i, target=t, why=why))
        if why in (None, "on the authors' list"):
            out.append((p, i, x, TARGETS.index(t), *seg, why is not None))
    return out, dropped, dict(person=p, moves=sum(t in TARGETS for t in order), filled_samples=filled, frame_error=fit)


def load(people):
    listed, moves, dropped, info = excluded(), [], [], []
    parts = to_scene(ring(TARGETS))[:, :2]
    for p in people:
        o, d, i = load_person(p, listed)
        moves += [Move(a, b, to_scene(x), parts, t, on, off, lst) for a, b, x, t, on, off, lst in o]
        dropped += d
        info.append(i)
    return moves, dropped, info


def track(move, rng, n=None):
    """What the models see: 30 positions per second from the start of the RECORDING, plus 4 mm noise."""
    n = n or int(len(move.path) / HZ * R.RATE)
    p = move.xy(np.arange(n) / R.RATE)
    return p + rng.normal(0, R.OBS_NOISE, p.shape)


# ---- simulated reaches with this layout --------------------------------------------------------------
T_SIM = 7.0         # as long as a typical recording


def sample_reach(rng):
    """Like reaches.sample_reach, but 25 cm instead of about 40 cm, faster, and with a long, random wait before it."""
    k = 0.25 / 0.40
    parts = to_scene(ring(TARGETS))[:, :2] + rng.uniform(-0.015 * k, 0.015 * k, (4, 2))
    target = int(rng.integers(4))
    start = START_SCENE + rng.normal(0, 0.01 * k, 2)
    onset, dur = rng.uniform(0.3, 5.5), rng.uniform(0.35, 1.0)
    bend = np.clip(rng.normal(0, 0.03 * k), -0.08 * k, 0.08 * k)
    first, end = target, parts[target] + rng.normal(0, 0.008, 2)
    end_first, t_switch, dur2 = end, np.inf, 0.0
    if rng.random() < R.P_CHANGE:
        first = int(rng.choice([j for j in range(4) if j != target]))
        end_first = parts[first] + rng.normal(0, 0.008, 2)
        t_switch, dur2 = onset + rng.uniform(0.3, 0.7) * dur, rng.uniform(0.35, 0.7)
    return R.Reach(start, parts, target, first, end_first, end, onset, dur, t_switch, dur2, bend)


def make_set(n, seed):
    rng, t = np.random.default_rng(seed), np.arange(int(T_SIM * R.RATE)) / R.RATE
    rs = [sample_reach(rng) for _ in range(n)]
    return rs, np.stack([r.xy(t) + rng.normal(0, R.OBS_NOISE, (len(t), 2)) for r in rs])


def real_copies(moves, n, seed):
    """n training tracks drawn from real movements, each with fresh noise and 0 to 1.5 s of extra rest in front
    (so that the time since the start of the recording says nothing). Cut or held to T_SIM."""
    rng, m = np.random.default_rng(seed), int(T_SIM * R.RATE)
    pick = rng.integers(len(moves), size=n)
    out = np.empty((n, m, 2))
    for k, i in enumerate(pick):
        t = np.maximum(np.arange(m) / R.RATE - rng.uniform(0, 1.5), 0)
        out[k] = moves[i].xy(t) + rng.normal(0, R.OBS_NOISE, (m, 2))
    return [moves[i] for i in pick], out
