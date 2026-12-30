import mujoco
import numpy as np
import pytest

from toolhelper import kinematics as K, safety, scene
from toolhelper.motion import A_MAX, V_MAX, Quintic
from toolhelper.robot import Robot


@pytest.fixture(scope="module")
def model():
    return scene.build().compile()


def test_forward_and_jacobian_match_mujoco(model):
    d, rng = mujoco.MjData(model), np.random.default_rng(0)
    hand = model.body("hand").id
    for _ in range(20):
        q = rng.uniform(K.Q_MIN, K.Q_MAX)
        d.qpos[:7] = q
        mujoco.mj_forward(model, d)
        p, R = K.forward(q)
        tip = d.xpos[hand] + d.xmat[hand].reshape(3, 3)[:, 2] * K.FINGER
        assert np.allclose(p, tip, atol=1e-6) and np.allclose(R, d.xmat[hand].reshape(3, 3), atol=1e-6)
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, d, jp, jr, tip, hand)
        assert np.allclose(K.jacobian(q), np.vstack([jp, jr])[:, :7], atol=1e-6)


def test_inverse_reaches_goals():
    rng = np.random.default_rng(1)
    for _ in range(30):
        goal = rng.uniform([0.35, -0.3, 0.1], [0.65, 0.3, 0.4])
        q = K.inverse(goal)
        p, R = K.forward(q)
        assert np.allclose(p, goal, atol=1e-4) and np.allclose(R, K.DOWN, atol=1e-3)
        assert (q >= K.Q_MIN).all() and (q <= K.Q_MAX).all()


def test_quintic_ends_and_limits():
    rng = np.random.default_rng(2)
    for _ in range(50):
        q0, q1, v0, a0 = rng.normal(size=(4, 7)) * np.array([[1], [1], [0.4], [1]])
        p = Quintic(q0, q1, v0, a0)
        for got, want in zip(p.sample(0.0), (q0, v0, a0)):
            assert np.allclose(got, want)
        for got, want in zip(p.sample(p.T), (q1, 0, 0)):
            assert np.allclose(got, want, atol=1e-8)
        t = np.linspace(0, p.T, 2001)[:, None]
        q, v, a = p.sample(t)
        assert np.allclose(np.gradient(q, t[:, 0], axis=0)[5:-5], v[5:-5], atol=1e-3)
        assert np.abs(v).max() < V_MAX * 1.2 and np.abs(a).max() < A_MAX * 1.2


def test_safety_distance_by_hand():
    assert safety.needed_distance(1.6, 0.5) == pytest.approx(0.765)
    assert safety.allowed_rate(0.765, 1.6, 0.5) == pytest.approx(1.0)
    assert safety.allowed_rate(0.740, 1.6, 0.5) == pytest.approx(0.5)
    assert safety.allowed_rate(0.70, 1.6, 0.5) == 0.0


def run(robot, seconds, rate=1.0):
    for k in range(int(seconds * 1000)):
        robot.step(rate)
        if robot.done:
            return k / 1000
    return None


def test_fetch_and_correct(model):
    r = Robot(model)
    for start, wrong_for in ((0, 0.0), (1, 0.3), (2, 0.9), (0, 1.4), (3, 1.9)):
        r.reset()
        r.fetch(start)
        if wrong_for:
            run(r, wrong_for)
        goal = (start + 2) % 4 if wrong_for else start
        r.fetch(goal)
        assert run(r, 12) is not None and r.holding == goal
        assert r.failed_grips == 0 and r.contacts == 0 and r.limit_hits == 0 and r.max_error < 0.02
        tip, _ = K.forward(r.d.qpos[:7])
        assert np.allclose(tip, scene.HANDOVER, atol=0.01)
        for i in range(4):          # every other tool is back in its slot
            if i != goal:
                assert np.allclose(r.d.xpos[r.tool_body[i]][:2], scene.SLOTS[i], atol=0.005)


def test_stop_and_go_on(model):
    r = Robot(model)
    r.fetch(1)
    run(r, 0.4)
    run(r, 0.4, rate=0.0)
    q = r.d.qpos[:7].copy()
    run(r, 0.3, rate=0.0)
    assert np.abs(r.d.qpos[:7] - q).max() < 1e-3        # really stands still
    assert run(r, 10) is not None and r.holding == 1


def test_held_tool_passes_the_others_with_room(model):
    """Tools do not collide in the simulation, so check here that the paths really keep them apart."""
    for i in range(4):
        r = Robot(model)
        r.fetch(i)
        gap = np.inf
        while not r.done:
            r.step()
            if r.holding == i:
                p = r.d.xpos[r.tool_body]
                bottom = p[i][2] - scene.TOOL_LENGTH
                for j in range(4):
                    if j != i and bottom < scene.GRIP_Z + 0.03:
                        gap = min(gap, np.linalg.norm(p[i][:2] - p[j][:2]))
        assert gap > 0.05


def test_changing_the_goal_at_any_time_touches_nothing(model):
    r = Robot(model)
    for start in range(4):
        for goal in range(4):
            for t in np.arange(0.1, 2.3, 0.15) if goal != start else ():
                r.reset()
                r.fetch(start)
                run(r, t)
                r.fetch(goal)
                assert run(r, 12) is not None and r.holding == goal
                assert r.contacts == 0 and r.limit_hits == 0 and r.failed_grips == 0, (start, goal, t)


def test_random_goal_changes_touch_nothing(model):
    """Many quick changes, also between "get ready" and "fetch", as robot C makes them."""
    r, rng = Robot(model), np.random.default_rng(4)
    for _ in range(80):
        r.reset()
        if rng.random() < 0.5:
            r.get_ready(*rng.choice(4, 2, replace=False))
            run(r, rng.uniform(0.03, 0.5))
        for _ in range(rng.integers(1, 6)):
            r.fetch(int(rng.integers(4)))
            run(r, rng.uniform(0.03, 0.8), rate=float(rng.choice([1, 1, 0.5])))
        goal = int(rng.integers(4))
        r.fetch(goal)
        assert run(r, 15) is not None and r.holding == goal
        assert r.contacts == 0 and r.limit_hits == 0 and r.failed_grips == 0 and r.max_error < 0.02


def test_cad_holder_stands_where_the_robot_expects_it():
    stl = scene.ROOT / "cad/holder.stl"
    m = scene.build(stl).compile()
    r = Robot(m)
    mujoco.mj_forward(m, r.d)
    g = m.geom("holder_cad")
    mesh = g.dataid[0]
    v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    p = v @ r.d.geom_xmat[g.id].reshape(3, 3).T + r.d.geom_xpos[g.id]
    want = np.array([[0.38, -0.28, 0.0], [0.46, 0.28, 0.08]])
    assert np.allclose([p.min(0), p.max(0)], want, atol=5e-4)
