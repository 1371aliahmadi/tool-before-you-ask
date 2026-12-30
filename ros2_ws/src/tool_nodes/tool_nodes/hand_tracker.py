"""Publishes the hand position 30 times per second, and once where the parts are.
Source for now: a simulated reach with camera noise. The track from a phone video would be published in the same way."""
import numpy as np
import rclpy
from geometry_msgs.msg import Point32, PointStamped, PolygonStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from toolhelper import episode as E, reaches as R

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)     # late nodes still get the message


class HandTracker(Node):
    def __init__(self):
        super().__init__("hand_tracker")
        rng = np.random.default_rng(self.declare_parameter("seed", 0).value)
        self.reach = R.sample_reach(rng)
        self.track, self.k = E.long_track(self.reach, rng), 0
        self.parts_pub = self.create_publisher(PolygonStamped, "parts", LATCHED)
        msg = PolygonStamped()
        msg.header.frame_id = "robot_base"
        msg.polygon.points = [Point32(x=float(x), y=float(y)) for x, y in self.reach.parts]
        self.parts_pub.publish(msg)
        self.pub = self.create_publisher(PointStamped, "hand", 10)
        self.get_logger().info(f"true target: {self.reach.target}")
        self.timer = None
        self.wait = self.create_timer(0.1, self.start_when_seen)

    def start_when_seen(self):
        if self.pub.get_subscription_count() >= 2:      # intent and safety_monitor are listening
            self.wait.cancel()
            self.timer = self.create_timer(1 / R.RATE, self.tick)

    def tick(self):
        if self.k >= len(self.track):
            return
        msg = PointStamped()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "robot_base"
        msg.point.x, msg.point.y = map(float, self.track[self.k])
        msg.point.z = float(self.reach.xyz(self.k / R.RATE)[2])
        self.pub.publish(msg)
        self.k += 1


def main():
    rclpy.init()
    try:
        rclpy.spin(HandTracker())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
