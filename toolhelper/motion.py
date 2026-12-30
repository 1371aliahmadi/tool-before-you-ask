"""Smooth timed motion in joint space, and a clock that can slow down for safety."""
import numpy as np

V_MAX = 1.5         # joint speed used by the planner [rad/s]; the robot's own limit is 2.175 (joints 1-4)
A_MAX = 7.0         # joint acceleration used by the planner [rad/s^2]; lowest limit of the robot is 7.5


class Quintic:
    """Fifth-order polynomial from (q0, v0, a0) to a stop at q1. Six conditions, six numbers."""

    def __init__(self, q0, q1, v0=None, a0=None):
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        v0 = np.zeros_like(q0) if v0 is None else np.asarray(v0, float)
        a0 = np.zeros_like(q0) if a0 is None else np.asarray(a0, float)
        dist = np.abs(q1 - q0).max()
        # from rest to rest the peak speed is 1.875 d/T and the peak acceleration 5.774 d/T^2
        T = max(1.875 * dist / V_MAX, np.sqrt(5.774 * dist / A_MAX), 0.05)
        best = (np.inf, T)
        for _ in range(40):     # already moving at the start: try longer times until the limits hold
            self._solve(q0, q1, v0, a0, T)
            _, v, a = self.sample(np.linspace(0, T, 25)[:, None])
            over = max(np.abs(v).max() / V_MAX, np.abs(a).max() / A_MAX)
            best = min(best, (over, T))
            if over <= 1.001:
                break
            T *= 1.08
        self._solve(q0, q1, v0, a0, best[1])        # if no time fits, take the least bad one

    def _solve(self, q0, q1, v0, a0, T):
        self.T = T
        d, v, a = q1 - q0 - v0 * T - a0 * T**2 / 2, -v0 - a0 * T, -a0
        self.c = np.array([q0, v0, a0 / 2,
                           (10 * d - 4 * v * T + a * T**2 / 2) / T**3,
                           (-15 * d + 7 * v * T - a * T**2) / T**4,
                           (6 * d - 3 * v * T + a * T**2 / 2) / T**5])

    def sample(self, t):
        t = np.clip(t, 0, self.T)
        c = self.c
        q = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))))
        v = c[1] + t * (2 * c[2] + t * (3 * c[3] + t * (4 * c[4] + t * 5 * c[5])))
        a = 2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))
        return q, v, a


class SlowClock:
    """Path time that runs at `rate` (1 = normal, 0 = stopped). The path stays the same, only slower.

    q(s), with s the path time:  speed = q'(s) * rate,  acceleration = q''(s) * rate^2 + q'(s) * change of rate.
    """
    CHANGE = 1 / 0.25       # from full speed to a stop in 0.25 s

    def __init__(self):
        self.rate = 1.0

    def tick(self, wanted, dt):
        """Moves the rate towards `wanted`. Returns path time passed and the change of rate."""
        old = self.rate
        self.rate = float(np.clip(wanted, old - self.CHANGE * dt, old + self.CHANGE * dt))
        return self.rate * dt, (self.rate - old) / dt
