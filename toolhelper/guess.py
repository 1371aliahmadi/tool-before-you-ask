"""Two ways to guess the target from the hand motion: a straight line and a small GRU."""
import numpy as np
import torch
from torch import nn

LAG = 5             # frames used to measure the direction of motion (5 / 30 Hz = 0.17 s)
MOVED = 0.02        # below this distance from the start [m] we say nothing


def velocity_step(track):
    """Displacement over the last LAG frames, only from the past. (T, 2) -> (T, 2)"""
    past = np.concatenate([np.repeat(track[:1], LAG, 0), track[:-LAG]])
    return track - past


def start_point(track):
    """Mean of the first (up to) 3 frames, using only frames seen so far. (T, 2)"""
    first = np.cumsum(track[:3], 0) / np.arange(1, len(track[:3]) + 1)[:, None]
    return first[np.minimum(np.arange(len(track)), len(first) - 1)]


# ---- baseline: nearest part along the straight line of motion -----------------------------------
def line_distance(track, parts):
    """Distance of each part from the ray that starts at the hand and points along its motion."""
    step = velocity_step(track)
    size = np.linalg.norm(step, axis=1, keepdims=True)
    u = step / np.maximum(size, 1e-9)
    rel = parts[None] - track[:, None]                      # hand -> part, (T, 4, 2)
    ahead = np.maximum((rel * u[:, None]).sum(-1), 0)       # how far along the ray (0 if behind)
    ahead = np.where(size > 0.015, ahead, 0)                # hand is still: use the plain distance
    return np.linalg.norm(rel - ahead[..., None] * u[:, None], axis=-1)


def line_probs(track, parts, sigma):
    d = line_distance(track, parts)
    logp = -d**2 / (2 * sigma**2)
    moved = np.linalg.norm(track - start_point(track), axis=1) > MOVED
    logp = np.where(moved[:, None], logp, 0.0)              # not moved yet: all parts equal
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


# ---- small GRU ------------------------------------------------------------------------------------
def features(track, parts):
    """(T, 12): hand position from its start, recent motion, and the way to each part, in 10 cm."""
    rel = (parts[None] - track[:, None]).reshape(len(track), -1)
    return (np.concatenate([track - start_point(track), velocity_step(track), rel], 1) / 0.1).astype(np.float32)


class IntentGRU(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(12, hidden, batch_first=True)     # reads only the past
        self.out = nn.Linear(hidden, 4)
        self.register_buffer("temperature", torch.ones(1))  # calibration, fitted on validation data

    def forward(self, x, h=None):
        y, h = self.gru(x, h)
        return self.out(y) / self.temperature, h


def train_gru(x, y, xv, yv, seed, device, epochs=30, batch=256):
    """Every frame is one training example; the label is the part where the hand really ends."""
    torch.manual_seed(seed)
    model = IntentGRU().to(device)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, y, xv, yv = (torch.as_tensor(a).to(device) for a in (x, y, xv, yv))
    ce, T = nn.CrossEntropyLoss(), x.shape[1]
    gen = torch.Generator().manual_seed(seed)
    best, state, log = 1e9, None, []
    for ep in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(batch):
            logits, _ = model(x[idx])
            loss = ce(logits.reshape(-1, 4), y[idx].repeat_interleave(T))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        with torch.no_grad():
            val = ce(model(xv)[0].reshape(-1, 4), yv.repeat_interleave(T)).item()
        log.append(val)
        if val < best:
            best, state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    # temperature scaling: one number that makes the probabilities less (or more) extreme
    with torch.no_grad():
        logits = model(xv)[0].reshape(-1, 4)
        temps = torch.linspace(0.5, 3, 126)
        nll = [ce(logits / t, yv.repeat_interleave(T)).item() for t in temps]
        model.temperature[:] = temps[int(np.argmin(nll))]
    return model.cpu(), log


class OnlineGRU:
    """Feeds one hand position at a time, as in the simulation and in ROS 2."""

    def __init__(self, model, parts):
        self.model, self.parts, self.track, self.h = model.eval(), np.asarray(parts), [], None

    def step(self, xy):
        self.track.append(np.asarray(xy, float))
        t = np.array(self.track)
        # features() needs the first 3 frames (start) and the last LAG + 1 frames
        start = t[:3].mean(0)
        past = t[max(len(t) - 1 - LAG, 0)]
        rel = (self.parts - t[-1]).reshape(-1)
        f = np.concatenate([t[-1] - start, t[-1] - past, rel]) / 0.1
        with torch.no_grad():
            logits, self.h = self.model(torch.as_tensor(f, dtype=torch.float32)[None, None], self.h)
        return torch.softmax(logits[0, 0].double(), -1).numpy()


def save(model, path):
    torch.save(model.state_dict(), path)


def load(path):
    m = IntentGRU()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()
