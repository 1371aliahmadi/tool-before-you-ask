"""Computed torque control: use the mass matrix so that every joint behaves like the same simple spring."""
import mujoco
import numpy as np

TAU_MAX = np.array([87.0, 87, 87, 87, 12, 12, 12])      # joint torque limits of the arm [Nm]
KP, KD = 400.0, 40.0                                    # KD = 2 * sqrt(KP): returns without swinging


def torque(model, data, q_des, v_des, a_des):
    """tau = M(q) (a_des + KP * position error + KD * speed error) + gravity and Coriolis - joint friction.

    M, gravity and friction come from MuJoCo. Returns the limited torque and whether a limit was hit.
    """
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, full)      # argument order of MuJoCo 4
    q, v = data.qpos[:7], data.qvel[:7]
    a = a_des + KP * (q_des - q) + KD * (v_des - v)
    tau = full[:7, :7] @ a + data.qfrc_bias[:7] - data.qfrc_passive[:7]
    return np.clip(tau, -TAU_MAX, TAU_MAX), bool((np.abs(tau) > TAU_MAX).any())
