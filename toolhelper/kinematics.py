"""Franka arm: forward kinematics, Jacobian and inverse kinematics, written out by hand.

The arm is a chain. Each joint frame sits at a fixed place in the previous frame and then turns by
its joint angle around its own z axis. Lengths are the published Franka values, as in the
mujoco_menagerie model; tests compare everything with MuJoCo.
"""
import numpy as np

# (offset in the previous frame [m], fixed turn around x [rad]) for joints 1 to 7
CHAIN = [((0, 0, 0.333), 0), ((0, 0, 0), -np.pi / 2), ((0, -0.316, 0), np.pi / 2), ((0.0825, 0, 0), np.pi / 2),
         ((-0.0825, 0.384, 0), -np.pi / 2), ((0, 0, 0), np.pi / 2), ((0.088, 0, 0), np.pi / 2)]
FLANGE, HAND_TURN, FINGER = 0.107, -np.pi / 4, 0.1034     # hand frame, and tip point between the fingers
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q_REST = np.array([0, -0.3, 0, -2.3, 0, 2.0, np.pi / 4])   # comfortable pose, used to break ties
DOWN = np.diag([1.0, -1.0, -1.0])                          # gripper points straight down


def _step(offset, turn_x, turn_z):
    """4x4 transform: move by offset, turn around x, then around the new z."""
    cx, sx, cz, sz = np.cos(turn_x), np.sin(turn_x), np.cos(turn_z), np.sin(turn_z)
    return np.array([[cz, -sz, 0, offset[0]],
                     [cx * sz, cx * cz, -sx, offset[1]],
                     [sx * sz, sx * cz, cx, offset[2]],
                     [0, 0, 0, 1.0]])


def frames(q):
    """Transforms of the 7 joint frames, the hand and the finger tip point. List of 9 (4, 4)."""
    T, out = np.eye(4), []
    for (offset, turn), angle in zip(CHAIN, q):
        T = T @ _step(offset, turn, angle)
        out.append(T)
    hand = T @ _step((0, 0, FLANGE), 0, HAND_TURN)
    return out + [hand, hand @ _step((0, 0, FINGER), 0, 0)]


def forward(q):
    """Position (3,) and rotation (3, 3) of the finger tip point."""
    T = frames(q)[-1]
    return T[:3, 3], T[:3, :3]


def jacobian(q):
    """(6, 7). Column i: tip velocity and turning speed when only joint i moves with 1 rad/s."""
    fr = frames(q)
    tip = fr[-1][:3, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        axis, origin = fr[i][:3, 2], fr[i][:3, 3]
        J[:3, i] = np.cross(axis, tip - origin)
        J[3:, i] = axis
    return J


def rotation_error(R_goal, R):
    """Small turn (axis * angle, world frame) that brings R to R_goal."""
    return 0.5 * sum(np.cross(R[:, k], R_goal[:, k]) for k in range(3))


def inverse(pos, R=DOWN, q0=Q_REST, damping=0.05, tol=1e-5, max_iter=300):
    """Damped least squares: repeat dq = J^T (J J^T + d^2 I)^-1 error until the tip is at the goal.

    The damping keeps dq small near poses where the arm cannot move in some direction.
    Seven joints for six numbers leave one free motion; it is used to stay near Q_REST.
    """
    q = np.array(q0, float)
    for _ in range(max_iter):
        p, Rq = forward(q)
        err = np.concatenate([pos - p, rotation_error(R, Rq)])
        if np.linalg.norm(err) < tol:
            return q
        J = jacobian(q)
        J_inv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
        free = (np.eye(7) - J_inv @ J) @ (0.05 * (Q_REST - q)) if np.linalg.norm(err) > 1e-2 else 0
        q = np.clip(q + J_inv @ err + free, Q_MIN, Q_MAX)
    raise ValueError(f"no joint angles found for {pos}")
