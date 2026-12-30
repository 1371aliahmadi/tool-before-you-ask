import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from toolhelper import perception as V, scene
from toolhelper.robot import Robot


def test_backproject_by_hand():
    K = np.array([[100.0, 0, 2], [0, 100, 2], [0, 0, 1]])
    depth = np.zeros((4, 4)); depth[1, 3] = 2.0
    p, _ = V.backproject(depth, K, np.eye(4), depth > 0)
    assert np.allclose(p, [[(3.5 - 2) * 2 / 100, (1.5 - 2) * 2 / 100, 2.0]])


def test_finds_all_tools_in_any_order():
    model = scene.build().compile()
    robot, cam, rng = Robot(model), V.Camera(model), np.random.default_rng(3)
    for _ in range(5):
        robot.true_xy = V.random_layout(rng)
        robot.reset()
        mujoco.mj_forward(model, robot.d)
        rgb, depth, T = cam.shoot(robot.d, 1.0, rng)
        found = V.find_tools(model, rgb, depth, cam.K, T)
        assert sorted(found) == [0, 1, 2, 3]
        for i, g in found.items():
            assert np.linalg.norm(g[:2] - robot.true_xy[i]) < 0.008
