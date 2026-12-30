"""Simulated hand reaches from a start point to one of four parts, and the usual work order.

Units: metres and seconds, robot base frame. x points from the robot to the person, y to the side.
"""
from dataclasses import dataclass

import numpy as np

N_PARTS = 4
RATE = 30.0                 # how often the camera gives a hand position [Hz]
T_TOTAL = 3.0               # length of one recording [s]
HAND_START = np.array([1.22, 0.0])
PARTS = np.array([[0.85, -0.225], [0.85, -0.075], [0.85, 0.075], [0.85, 0.225]])   # 15 cm apart
OBS_NOISE = 0.004           # noise of one measured hand position [m]
P_CHANGE = 0.15             # share of reaches where the person changes their mind


def min_jerk(s):
    """Smooth 0 -> 1 curve with zero speed and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class Reach:
    start: np.ndarray       # (2,)
    parts: np.ndarray       # (4, 2) part positions in this scene
    target: int             # the part the hand really ends at
    first: int              # the part it first went to (== target if no change of mind)
    end_first: np.ndarray   # end point of the first movement
    end: np.ndarray         # final end point
    onset: float            # time the hand starts to move
    dur: float              # duration of the first movement
    t_switch: float         # time of the change of mind (inf if none)
    dur2: float             # duration of the correcting movement
    bend: float             # sideways bend of the path [m]

    @property
    def arrive(self):
        """Time at which the hand has arrived for good."""
        if np.isinf(self.t_switch):
            return self.onset + self.dur
        return max(self.onset + self.dur, self.t_switch + self.dur2)

    def xy(self, t):
        """True hand position at time(s) t, shape (..., 2)."""
        t = np.asarray(t, float)
        s = min_jerk((t - self.onset) / self.dur)[..., None]
        line = self.end_first - self.start
        side = np.array([-line[1], line[0]]) / np.linalg.norm(line)
        p = self.start + s * line + self.bend * np.sin(np.pi * s) * side
        if np.isfinite(self.t_switch):      # add a second smooth movement on top of the first
            s2 = min_jerk((t - self.t_switch) / self.dur2)[..., None]
            p = p + s2 * (self.end - self.end_first)
        return p

    def xyz(self, t):
        """Same path with a height: the hand lifts a little on the way. Used in the 3D simulation."""
        s = min_jerk((np.asarray(t, float) - self.onset) / (self.arrive - self.onset))
        z = 0.05 + 0.05 * np.sin(np.pi * s)
        return np.concatenate([self.xy(t), np.asarray(z)[..., None]], axis=-1)

    def observe(self, rng):
        """Noisy camera track (T, 2) at RATE Hz."""
        p = self.xy(frame_times())
        return p + rng.normal(0, OBS_NOISE, p.shape)


def frame_times():
    return np.arange(int(T_TOTAL * RATE)) / RATE


def sample_reach(rng, target=None):
    target = int(rng.integers(N_PARTS)) if target is None else int(target)
    parts = PARTS + rng.uniform(-0.015, 0.015, PARTS.shape)
    start = HAND_START + rng.normal(0, 0.01, 2)
    onset, dur = rng.uniform(0.3, 0.6), rng.uniform(0.7, 1.5)
    bend = np.clip(rng.normal(0, 0.03), -0.08, 0.08)
    end = parts[target] + rng.normal(0, 0.008, 2)
    first, end_first, t_switch, dur2 = target, end, np.inf, 0.0
    if rng.random() < P_CHANGE:
        first = int(rng.choice([k for k in range(N_PARTS) if k != target]))
        end_first = parts[first] + rng.normal(0, 0.008, 2)
        t_switch = onset + rng.uniform(0.3, 0.7) * dur
        dur2 = rng.uniform(0.6, 1.0)
    return Reach(start, parts, target, first, end_first, end, onset, dur, t_switch, dur2, bend)


def make_set(n, seed, targets=None):
    """n reaches and their noisy tracks (n, T, 2)."""
    rng = np.random.default_rng(seed)
    reaches = [sample_reach(rng, None if targets is None else targets[i]) for i in range(n)]
    return reaches, np.stack([r.observe(rng) for r in reaches])


# ---- work order -------------------------------------------------------------------------------
def order_matrix(kind):
    """Row = part used last, column = probability of the next part."""
    if kind == "random":
        return np.full((N_PARTS, N_PARTS), 1 / N_PARTS)
    m = np.full((N_PARTS, N_PARTS), 0.05)       # fixed order 0-1-2-3-0..., followed 85% of the time
    for i in range(N_PARTS):
        m[i, (i + 1) % N_PARTS] = 0.85
    return m


def learn_order(kind, seed, n=200):
    """The robot does not know the true matrix: it counts n earlier steps (plus one, so no zeros)."""
    rng, true = np.random.default_rng(seed), order_matrix(kind)
    counts, part = np.ones((N_PARTS, N_PARTS)), 0
    for _ in range(n):
        nxt = rng.choice(N_PARTS, p=true[part])
        counts[part, nxt] += 1
        part = nxt
    return counts / counts.sum(1, keepdims=True)


def sample_tasks(kind, n, seed):
    """n independent (last part, next part) pairs."""
    rng, true = np.random.default_rng(seed), order_matrix(kind)
    prev = rng.integers(N_PARTS, size=n)
    return prev, np.array([rng.choice(N_PARTS, p=true[p]) for p in prev])
