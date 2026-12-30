"""Decides from the belief, plans the motion and sends joint commands 100 times per second.
There is no real arm: the MuJoCo robot runs inside this node, 10 steps of 1 ms per tick."""
import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tool_interfaces.msg import Belief, RobotState, SpeedScale

from toolhelper import episode as E, scene
from toolhelper.belief import go_limit
from toolhelper.robot import Robot


class Planner(Node):
    def __init__(self):
        super().__init__("planner")
        c = json.load(open(scene.ROOT / "results/step2_costs.json"))
        self.policy = E.Policy(self.declare_parameter("robot", "C").value, go_limit(c["saved"], c["lost"]))
        self.robot = Robot(scene.build(E.default_holder()).compile())
        self.rate, self.rate_time, self.new_belief, self.done = 0.0, 0.0, None, False
        self.delays, self.late = [], 0
        self.cmd = self.create_publisher(JointState, "joint_command", 10)
        self.state = self.create_publisher(RobotState, "robot_state", 10)
        self.create_subscription(Belief, "belief", self.on_belief, 10)
        self.create_subscription(SpeedScale, "speed_scale", self.on_rate, 10)
        self.create_timer(0.01, self.tick)

    def on_rate(self, msg):
        self.rate, self.rate_time = msg.rate, time.monotonic()

    def on_belief(self, msg):
        arrived = msg.arrived if msg.arrived >= 0 else None
        self.policy.act(self.robot, np.array(msg.p), msg.moving, arrived)
        self.new_belief, self.arrived = msg.header.stamp, arrived

    def tick(self):
        begin = time.perf_counter()
        r = self.robot
        # no word from the safety monitor for 0.1 s: stop
        rate = self.rate if time.monotonic() - self.rate_time < 0.1 else 0.0
        for _ in range(10):
            r.step(rate)
        now = self.get_clock().now()
        cmd = JointState(name=[f"joint{i + 1}" for i in range(7)], position=r.q.tolist(), velocity=r.v.tolist(),
                         effort=r.d.ctrl[:7].tolist())
        # the stamp says which hand position this command is based on
        cmd.header.stamp = self.new_belief if self.new_belief is not None else now.to_msg()
        cmd.header.frame_id = "from_hand" if self.new_belief is not None else ""
        self.cmd.publish(cmd)
        if self.new_belief is not None:
            self.delays.append((self.get_clock().now() - rclpy.time.Time.from_msg(self.new_belief)).nanoseconds / 1e6)
            self.new_belief = None
        st = RobotState(q=r.d.qpos[:7].tolist(), tool_length=scene.TOOL_LENGTH if r.holding is not None else 0.0,
                        dq_plan=(r.path.sample(r.s)[1] if r.path is not None else np.zeros(7)).tolist())
        st.header.stamp = now.to_msg()
        self.state.publish(st)
        self.late += time.perf_counter() - begin > 0.01
        if r.done and self.arrived is not None and not self.done:
            self.done = True
            d = np.array(self.delays)
            self.get_logger().info(f"tool {r.holding} is there; delay hand -> command [ms]: median {np.median(d):.1f}, "
                                   f"95% {np.percentile(d, 95):.1f}, max {d.max():.1f}, n {len(d)}; late ticks {self.late}")


def main():
    rclpy.init()
    try:
        rclpy.spin(Planner())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
