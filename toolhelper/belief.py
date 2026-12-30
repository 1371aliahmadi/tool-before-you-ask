"""Bayes' rule and the decision: wait, get ready, or go. Small enough to check by hand."""
import numpy as np


def bayes(prior, fit):
    """prior: probability of each part before the hand moves (work order).
    fit: how well the hand motion fits each part (any positive scale).

    `fit` must describe the WHOLE motion so far. The GRU and the line model both do, so we join
    prior and motion once per frame, from the start. Multiplying frame after frame would count the
    same motion many times and make the robot far too sure.
    """
    p = np.asarray(prior, float) * np.asarray(fit, float)
    return p / p.sum(-1, keepdims=True)


def go_limit(saved, lost):
    """Go early only if p * saved > (1 - p) * lost, that is p > lost / (saved + lost)."""
    return lost / (saved + lost)


def decide(belief, limit, ready_limit=0.8):
    """Returns ("go", part), ("ready", (a, b)) or ("wait", None)."""
    order = np.argsort(belief)[::-1]
    a, b = int(order[0]), int(order[1])
    if belief[a] > limit:
        return "go", a
    if belief[a] + belief[b] > ready_limit:
        return "ready", (a, b)
    return "wait", None
