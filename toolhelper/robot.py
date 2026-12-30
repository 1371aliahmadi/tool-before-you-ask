"""The robot at work: a list of steps (move, grip, release), executed with torque control in MuJoCo."""
import mujoco
import numpy as np

from . import kinematics as K, safety, scene
from .control import torque
from .motion import Quintic, SlowClock

GRIP_TIME = 0.15                                    # closing or opening the fingers [s]
GRIP_TOL = np.array([0.010, 0.025, 0.015])          # how far off the grip point may be, x y z [m]


class Robot:
    def __init__(self, model, tool_xy=None, true_xy=None):
        """tool_xy: where the robot BELIEVES the tools stand; true_xy: where they really stand (default: the slots)."""
        self.m, self.d = model, mujoco.MjData(model)
        self.true_xy = scene.SLOTS if true_xy is None else np.asarray(true_xy)
        xy = self.true_xy if tool_xy is None else np.asarray(tool_xy)
        self.xy = xy
        z = scene.GRIP_Z
        self.q_home = K.inverse(scene.HOME)
        self.q_above = [K.inverse([*p, z + scene.LIFT], q0=self.q_home) for p in xy]
        self.q_slot = [K.inverse([*p, z], q0=q) for p, q in zip(xy, self.q_above)]
        self.q_give = K.inverse(scene.HANDOVER, q0=self.q_home)
        self.tool_body = [model.body(t).id for t in scene.TOOLS]
        self.eq = {(p, i): model.equality(f"{p}_{t}").id for p in ("world", "hand") for i, t in enumerate(scene.TOOLS)}
        self.hand_body = model.body("hand").id
        self.reset()

    def reset(self):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[:7], d.qpos[7:9] = self.q_home, 0.04
        scene.place_tools(self.m, d, self.true_xy)
        for (parent, i), e in self.eq.items():
            d.eq_active[e] = parent == "world"
        mujoco.mj_forward(self.m, d)
        for i in range(4):
            self._weld("world", i)
        self.q, self.v, self.a = self.q_home.copy(), np.zeros(7), np.zeros(7)
        self.clock, self.path, self.s = SlowClock(), None, 0.0
        self.braking = False
        self.steps, self.dwell = [], 0.0            # work still to do; time left at the current grip step
        self.holding, self.goal, self.near_slot = None, None, None
        self.grips, self.starts, self.failed_grips, self.done = [], [], 0, False
        self.limit_hits, self.max_error, self.contacts = 0, 0.0, 0
        self.min_gap = np.inf
        self.frames = K.frames(self.q)

    # ---- plans -----------------------------------------------------------------------------------
    def fetch(self, i):
        """Bring tool i. Works in any situation: wrong tool in the gripper, halfway down, and so on."""
        if self.goal == i:
            return
        self.goal, self.done = i, False
        self.starts.append(i)
        self._change_to(lambda: self._fetch_steps(i))

    def _change_to(self, make_steps):
        """Start new steps now, or first stop on the old path if the new path would not be safe to take."""
        steps = make_steps()
        if self.path is not None and (self.near_slot is not None or self._dips(steps[0][1])):
            self.braking, self.make_steps = True, make_steps
        else:
            self.braking = False
            self._start(steps)

    def _dips(self, q_goal):
        """A path that starts while the arm is moving can swing low before it reaches its goal."""
        path = Quintic(self.q, q_goal, self.v, self.a)
        z = [K.forward(path.sample(t)[0])[0][2] for t in np.linspace(0, path.T, 12)]
        return min(z) < min(z[0], z[-1]) - 0.02

    def _fetch_steps(self, i):
        steps = []
        if self.dwell > 0:                          # fingers are closing: finish that first
            steps.append(self.steps[0])
            j = self.steps[0][1]
            holding, low = (j if self.steps[0][0] == "grip" else None), j
        else:
            holding, low = self.holding, self.near_slot
        if holding is not None and holding != i:    # put the wrong tool back
            if low is None:
                steps.append(("move", self.q_above[holding], None))
            steps += [("move", self.q_slot[holding], holding), ("release", holding),
                      ("move", self.q_above[holding], None)]
        elif low is not None and (low != i or holding == i):
            steps.append(("move", self.q_above[low], None))
        if holding != i:
            if low != i or holding is not None:
                steps.append(("move", self.q_above[i], None))
            steps += [("move", self.q_slot[i], i), ("grip", i), ("move", self.q_above[i], None)]
        return steps + [("move", self.q_give, None)]

    def get_ready(self, a, b):
        """Move above the middle between two likely tools."""
        mid = np.array([*(self.xy[a] + self.xy[b]) / 2, scene.GRIP_Z + scene.LIFT])
        q_mid = K.inverse(mid, q0=self.q_home)
        self._change_to(lambda: [("move", q_mid, None)])

    def _start(self, steps):
        self.steps = steps
        if self.dwell <= 0:
            self._next_path()

    def _next_path(self):
        self.path = None
        if self.steps and self.steps[0][0] == "move":
            if self.steps[0][2] is not None:
                self.near_slot = self.steps[0][2]
            self.path, self.s = Quintic(self.q, self.steps[0][1], self.v, self.a), 0.0
        elif self.steps:
            self.dwell = GRIP_TIME

    def _finish_step(self):
        kind, what = self.steps[0][:2]
        if kind == "grip":
            self._grip(what)
        elif kind == "release":
            self._weld("world", what)
            self.d.eq_active[self.eq["hand", what]] = 0
            self.holding = None
        elif self.steps[0][2] is None:
            self.near_slot = None
        self.steps.pop(0)
        if not self.steps and self.holding is not None and self.holding == self.goal:
            self.done = True
        self._next_path()

    # ---- gripping --------------------------------------------------------------------------------
    def _weld(self, parent, i):
        """Fix tool i to the world or to the gripper, exactly where it is now."""
        d, e, b = self.d, self.eq[parent, i], self.tool_body[i]
        if parent == "world":
            pos, quat = d.xpos[b].copy(), d.xquat[b].copy()
        else:
            inv_p, inv_q, pos, quat = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
            mujoco.mju_negPose(inv_p, inv_q, d.xpos[self.hand_body], d.xquat[self.hand_body])
            mujoco.mju_mulPose(pos, quat, inv_p, inv_q, d.xpos[b], d.xquat[b])
        d.eq_active[e] = 1
        self.m.eq_data[e, :11] = [0, 0, 0, *pos, *quat, 1]     # anchor, relative pose, turning strength

    def _grip(self, i):
        """The tool is FIXED to the gripper if the fingers are close enough; no friction is simulated."""
        tip, _ = K.forward(self.d.qpos[:7])
        if (np.abs(tip - self.d.xpos[self.tool_body[i]]) < GRIP_TOL).all():
            self._weld("hand", i)
            self.d.eq_active[self.eq["world", i]] = 0
            self.holding = i
            self.grips.append(i)
        else:
            self.failed_grips += 1

    # ---- one control step (1 ms) -----------------------------------------------------------------
    def step(self, rate=1.0):
        dt = self.m.opt.timestep
        ds, change = self.clock.tick(0.0 if self.braking else rate, dt)
        if self.dwell > 0:
            self.v, self.a = np.zeros(7), np.zeros(7)
            self.dwell -= dt
            if self.dwell <= 0:
                self.dwell = 0.0
                self._finish_step()
        elif self.path is not None:
            self.s += ds
            q, dq, ddq = self.path.sample(self.s)
            r = self.clock.rate
            self.q, self.v, self.a = q, dq * r, ddq * r**2 + dq * change
            if self.braking and (r == 0 or self.s >= self.path.T):      # stands still now
                if self.s >= self.path.T and self.steps[0][2] is None:
                    self.near_slot = None
                self.braking, self.clock.rate = False, 1.0
                self.v, self.a, self.path = np.zeros(7), np.zeros(7), None
                self._start(self.make_steps())
            elif self.s >= self.path.T:
                self._finish_step()
        else:
            self.v, self.a = np.zeros(7), np.zeros(7)
        tau, hit = torque(self.m, self.d, self.q, self.v, self.a)
        closing = self.holding is not None or (self.steps and self.steps[0][0] == "grip" and self.dwell > 0)
        self.d.ctrl[:7], self.d.ctrl[7] = tau, 60 if closing else 255
        mujoco.mj_step(self.m, self.d)
        self.limit_hits += hit
        self.max_error = max(self.max_error, np.abs(self.q - self.d.qpos[:7]).max())
        self.contacts += self.d.ncon > 0

    def speed_plan(self):
        """Tip speed the plan would have at full rate [m/s]."""
        if self.path is None:
            return 0.0
        dq = self.path.sample(self.s)[1]
        return float(np.linalg.norm((K.jacobian(self.d.qpos[:7]) @ dq)[:3]))

    def gap(self, hand):
        """Distance between hand and robot, from the measured joint angles."""
        self.frames = K.frames(self.d.qpos[:7])
        return safety.hand_distance(self.frames, hand, scene.TOOL_LENGTH if self.holding is not None else 0.0)
