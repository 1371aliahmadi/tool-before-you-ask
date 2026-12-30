"""Hand positions in, belief over the four parts out. The same code as in the simulation experiments."""
import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PointStamped, PolygonStamped
from rclpy.node import Node
from tool_interfaces.msg import Belief

from toolhelper import episode as E, guess, reaches as R, scene
from toolhelper.belief import bayes

from .hand_tracker import LATCHED


class Intent(Node):
    def __init__(self):
        super().__init__("intent")
        torch.set_num_threads(1)
        order = R.learn_order(self.declare_parameter("order", "random").value, seed=11)
        self.prior = order[self.declare_parameter("last_part", 0).value]
        self.model = guess.load(scene.ROOT / "results/gru.pt")
        guess.OnlineGRU(self.model, R.PARTS).step(R.HAND_START)     # the first call is slow: do it now
        self.net, self.track, self.moving, self.arrived = None, [], False, -1
        self.pub = self.create_publisher(Belief, "belief", 10)
        self.create_subscription(PolygonStamped, "parts", self.on_parts, LATCHED)
        self.create_subscription(PointStamped, "hand", self.on_hand, 10)

    def on_parts(self, msg):
        parts = np.array([[p.x, p.y] for p in msg.polygon.points])
        self.net, self.arrival = guess.OnlineGRU(self.model, parts), E.Arrival(parts)

    def on_hand(self, msg):
        if self.net is None:
            return
        xy = np.array([msg.point.x, msg.point.y])
        self.track.append(xy)
        t = self.track
        speed = np.linalg.norm(xy - t[max(len(t) - 1 - guess.LAG, 0)]) * R.RATE / guess.LAG
        self.moving = self.moving or np.linalg.norm(xy - np.mean(t[:3], 0)) > guess.MOVED
        fit = self.net.step(xy) if self.arrived < 0 else None
        out = Belief(header=msg.header, moving=bool(self.moving))
        if self.arrived < 0 and self.moving:
            hit = self.arrival.step(xy, speed)
            self.arrived = -1 if hit is None else hit
        p = bayes(self.prior, fit) if self.moving and fit is not None else self.prior
        if self.arrived >= 0:
            p = np.eye(4)[self.arrived]
        out.p, out.arrived = [float(v) for v in p], int(self.arrived)
        self.pub.publish(out)


def main():
    rclpy.init()
    try:
        rclpy.spin(Intent())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
