"""One run: a hand reaches for a part, the robot brings the tool. Robots A, B and C differ only in `Policy`."""
import numpy as np

from . import guess, reaches as R, safety, scene
from .belief import bayes, decide

MAX_TIME = 15.0
MOVED = guess.MOVED             # the hand counts as moving after 2 cm


class Arrival:
    """The hand has arrived: 3 camera frames in a row it is slow and within 5 cm of one part."""

    def __init__(self, parts):
        self.parts, self.count = parts, 0

    def step(self, xy, speed):
        d = np.linalg.norm(self.parts - xy, axis=1)
        self.count = self.count + 1 if d.min() < 0.05 and speed < 0.15 else 0
        return int(d.argmin()) if self.count >= 3 else None


class Policy:
    """kind A: wait until the hand has arrived.  B: go with the first best guess, correct on arrival.
    C: every camera frame decide from belief and cost: wait, get ready or go (may change its mind).
    Only for step 9: correct=False keeps the first "go" until the hand has arrived; margin = how much more
    likely another part must be than the current one before C switches."""

    def __init__(self, kind, limit=None, ready=True, correct=True, margin=0.0):
        self.kind, self.limit, self.ready, self.correct, self.margin = kind, limit, ready, correct, margin
        self.pair = None

    def act(self, robot, belief, moving, arrived):
        """Returns the tool it wants now (None = no decision)."""
        if arrived is not None:
            robot.fetch(arrived)
        elif not moving or self.kind == "A":
            return
        elif self.kind == "B":
            if robot.goal is None:
                robot.fetch(int(np.argmax(belief)))
        else:
            what, which = decide(belief, self.limit)
            if what == "go":
                now = robot.goal
                if now is None or (self.correct and belief[which] >= belief[now] + self.margin):
                    robot.fetch(which)
            elif what == "ready" and self.ready and robot.goal is None and set(which) != self.pair:
                robot.get_ready(*which)
                self.pair = set(which)


def run(robot, reach, track, prior, model, policy, on_step=None):
    """track: noisy camera positions of the hand (T, 2), one every 1 / RATE s; long enough for the whole run."""
    robot.reset()
    dt = robot.m.opt.timestep
    per_frame = 1 / R.RATE
    net, arrival = guess.OnlineGRU(model, reach.parts), Arrival(reach.parts)
    hand_id = robot.m.body("human_hand").mocapid[0]
    for i, p in enumerate(reach.parts):
        robot.d.mocap_pos[robot.m.body(f"part{i}").mocapid[0]] = [*p, 0.015]
    belief, frame, arrived, rate, moving = np.asarray(prior), -1, None, 1.0, False
    t_seen, first_goal, stopped, k, speed = None, None, 0, 0, 0.0
    while k * dt < MAX_TIME:
        t = k * dt
        if int(t / per_frame + 1e-9) > frame:               # a new camera frame
            frame += 1
            xy = track[frame]
            speed = np.linalg.norm(xy - track[max(frame - guess.LAG, 0)]) / (guess.LAG * per_frame)
            moving = moving or np.linalg.norm(xy - track[:min(frame + 1, 3)].mean(0)) > MOVED
            if arrived is None:
                belief = bayes(prior, net.step(xy)) if moving else np.asarray(prior)
                arrived = arrival.step(xy, speed) if moving else None
                if arrived is not None:
                    t_seen = t
                policy.act(robot, belief, moving, arrived)
                if first_goal is None and robot.goal is not None:
                    first_goal = (robot.goal, t)
        true_hand = reach.xyz(t)
        if k % 10 == 0:                                     # 100 times per second: safety and logging
            seen = np.array([*track[frame], true_hand[2]])
            rate = safety.allowed_rate(robot.gap(seen), speed, robot.speed_plan())
            robot.min_gap = min(robot.min_gap, safety.hand_distance(
                robot.frames, true_hand, scene.TOOL_LENGTH if robot.holding is not None else 0.0))
            stopped += rate < 0.99 and robot.path is not None
            robot.d.mocap_pos[hand_id] = true_hand
        robot.step(rate)
        k += 1
        if on_step is not None:
            on_step(robot, t, belief, rate)
        if robot.done and arrived is not None:
            break
    ok = robot.done and robot.holding == reach.target
    return dict(target=reach.target, changed=int(np.isfinite(reach.t_switch)), ok=int(ok),
                time=k * dt - reach.onset if ok else np.nan,            # hand starts -> tool is there
                wait=k * dt - reach.arrive if ok else np.nan,           # hand is at the part -> tool is there
                arrive=reach.arrive - reach.onset, seen=(t_seen or np.nan) - reach.onset,
                first_goal=first_goal[0] if first_goal else -1,
                start=first_goal[1] - reach.onset if first_goal else np.nan,
                wrong_starts=sum(g != reach.target for g in robot.starts), starts=len(robot.starts),
                wrong_fetch=sum(g != reach.target for g in robot.grips),
                failed_grips=robot.failed_grips, min_gap=robot.min_gap, slowed=stopped * 0.01,
                limit_hits=robot.limit_hits, contacts=robot.contacts, max_error=robot.max_error)


def long_track(reach, rng):
    """Camera track that covers the whole run; after the reach the hand rests at the part."""
    p = reach.xy(np.arange(int(MAX_TIME * R.RATE) + 2) / R.RATE)
    return p + rng.normal(0, R.OBS_NOISE, p.shape)


def make_runs(kind, n, seed):
    """n paired runs for one work order: reaches, tracks and the prior the robot has learned."""
    prev, tgt = R.sample_tasks(kind, n, seed)
    order = R.learn_order(kind, seed=11)
    rng = np.random.default_rng(seed + 1)
    rs = [R.sample_reach(rng, t) for t in tgt]
    return rs, [long_track(r, rng) for r in rs], order[prev]


# ---- many runs on many CPU cores -------------------------------------------------------------------
_W = {}


def _init(holder):
    import torch
    torch.set_num_threads(1)
    _W["model"] = guess.load(scene.ROOT / "results/gru.pt")
    _W["scene"] = scene.build(holder).compile()


def _job(job):
    reach, track, prior, args, tag, tool_xy = job
    robot = Robot(_W["scene"], *(tool_xy or ()))
    return {**tag, **run(robot, reach, track, prior, _W["model"], Policy(**args))}


from .robot import Robot  # noqa: E402


def run_all(jobs, holder=None, workers=16):
    """jobs: list of (reach, track, prior, policy arguments, tags, (believed, true tool positions) or None)."""
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, _init, (holder,)) as pool:
        return pool.map(_job, jobs, chunksize=4)


def default_holder():
    p = scene.ROOT / "cad/holder.stl"
    return str(p) if p.exists() else None


def write_csv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
