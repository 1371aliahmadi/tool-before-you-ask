"""Slow down or stop near the hand. A simplified rule, NOT a certified safety function."""
import numpy as np

T_REACT = 0.1           # until the robot reacts [s]
T_STOP = 0.3            # until it has stopped [s]
BRAKE = 0.075           # distance it still moves while braking [m]
HAND_RADIUS = 0.05
# parts of the robot as thick lines between two frames of kinematics.frames(): (from, to, radius)
CAPSULES = [(3, 4, 0.07), (4, 6, 0.07), (6, 7, 0.06), (7, 8, 0.05)]


def needed_distance(v_hand, v_robot):
    """Distance that must stay free: the hand and the robot both keep moving until the robot stands still."""
    return v_hand * (T_REACT + T_STOP) + v_robot * T_REACT + BRAKE


def allowed_rate(distance, v_hand, v_robot):
    """Speed factor 0..1 so that needed_distance(v_hand, rate * v_robot) <= distance."""
    room = distance - needed_distance(v_hand, 0.0)
    if room <= 0:
        return 0.0
    return float(min(1.0, room / max(v_robot * T_REACT, 1e-9)))


def point_to_segment(p, a, b):
    d = b - a
    s = np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-12), 0, 1)
    return np.linalg.norm(p - a - s * d)


def hand_distance(frames, hand, tool_length=0.0):
    """Gap between the hand (a ball) and the arm, gripper and held tool."""
    gap = min(point_to_segment(hand, frames[i][:3, 3], frames[j][:3, 3]) - r for i, j, r in CAPSULES)
    if tool_length > 0:
        tip = frames[8][:3, 3]
        end = tip + frames[8][:3, 2] * tool_length
        gap = min(gap, point_to_segment(hand, tip, end) - 0.015)
    return gap - HAND_RADIUS
