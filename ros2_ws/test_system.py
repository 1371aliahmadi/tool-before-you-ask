"""System tests of the safety node. Run after `source ros2_ws/env.sh`:  python -m pytest ros2_ws/test_system.py"""
import subprocess
import time

import pytest

rclpy = pytest.importorskip("rclpy")
from geometry_msgs.msg import PointStamped  # noqa: E402
from tool_interfaces.msg import RobotState, SpeedScale  # noqa: E402

from toolhelper.kinematics import Q_REST  # noqa: E402


@pytest.fixture()
def bench():
    p = subprocess.Popen(["ros2", "run", "safety_monitor", "safety_monitor"], start_new_session=True)
    rclpy.init()
    node = rclpy.create_node("bench")
    node.rates = []
    hand, robot = node.create_publisher(PointStamped, "hand", 10), node.create_publisher(RobotState, "robot_state", 10)
    node.create_subscription(SpeedScale, "speed_scale", lambda m: node.rates.append(m.rate), 10)

    def feed(seconds, x, send_hand=True):
        node.rates.clear()
        end = time.time() + seconds
        while time.time() < end:
            now = node.get_clock().now().to_msg()
            if send_hand:
                m = PointStamped()
                m.header.stamp, m.header.frame_id = now, "robot_base"
                m.point.x, m.point.z = x, 0.3
                hand.publish(m)
            s = RobotState(q=Q_REST.tolist(), dq_plan=[0.5] * 7)
            s.header.stamp = now
            robot.publish(s)
            rclpy.spin_once(node, timeout_sec=0)
            time.sleep(0.005)
        return node.rates[-1]

    t0 = time.time()
    while hand.get_subscription_count() == 0 and time.time() - t0 < 10:
        time.sleep(0.05)
    yield feed
    node.destroy_node()
    rclpy.shutdown()
    import os, signal
    os.killpg(p.pid, signal.SIGINT)     # only the process group started above
    p.wait(10)


def test_far_near_and_silent_hand(bench):
    assert bench(1.0, 1.3) == 1.0               # hand far away and still: full speed
    assert bench(1.0, 0.45) == 0.0              # hand at the gripper: stop
    assert bench(1.0, 1.3) == 1.0
    assert bench(0.6, 1.3, send_hand=False) == 0.0      # camera silent for more than 0.2 s: stop
