"""Step 7: only the past is used, the frame is right, start and end times never reach a model."""
import inspect
from dataclasses import replace

import numpy as np
import pytest

from toolhelper import guess, real, reaches as R


def fake_move():
    t = np.arange(1500) / 250
    s = R.min_jerk((t - 3) / 0.5)[:, None]
    data = s * real.ring(5)
    seg = real.segment(data)
    return real.Move(1, 0, real.to_scene(data), real.to_scene(real.ring(real.TARGETS))[:, :2], 1, *seg, False)


def test_gaps_are_filled_only_from_the_past():
    x = np.arange(30.0).reshape(10, 3)
    x[4:6] = np.nan
    y, gap = real.hold(x)
    assert gap == 2 and (y[4:6] == x[3]).all() and (y[6:] == x[6:]).all()
    z = x.copy()
    z[6:] += 100                                    # another future gives the same filling
    assert (real.hold(z)[0][:6] == y[:6]).all()
    x[0] = np.nan
    assert np.isnan(real.hold(x)[0][0]).all()       # nothing seen yet: stays missing, the movement is dropped


def test_sample_at_30_hz_is_never_from_the_future():
    m = fake_move()
    m.path = np.repeat(np.arange(1500.0)[:, None], 3, 1)
    for k in range(150):
        assert m.xyz(k / R.RATE)[0] / 250 <= k / R.RATE + 1e-9


def test_scene_keeps_lengths_and_sides():
    p = real.to_scene(real.ring(real.TARGETS))
    assert np.allclose(np.linalg.norm(p[:, :2] - real.START_SCENE, axis=1), 0.25)       # not scaled
    assert (np.diff(p[:, 1]) > 0).all() and (p[:, 0] < real.START_SCENE[0]).all()       # left to right, towards the robot


def test_rigid_finds_a_turned_and_shifted_frame():
    a = np.vstack([[0, 0, 0], real.ring(real.ANCHORS)])
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    q *= np.linalg.det(q)
    r, s = real.rigid(a @ q.T + [1, 2, 3], a)
    assert np.allclose((a @ q.T + [1, 2, 3]) @ r.T + s, a)


def test_start_and_end_time_change_nothing_for_the_models():
    m = fake_move()
    other = replace(m, onset=0.1, arrive=0.2)
    a, b = (real.track(x, np.random.default_rng(0)) for x in (m, other))
    assert (a == b).all() and (guess.features(a, m.parts) == guess.features(b, m.parts)).all()
    assert list(inspect.signature(guess.features).parameters) == ["track", "parts"]
    assert 2.9 < m.onset < 3.2 and 3.3 < m.arrive < 3.6


@pytest.mark.parametrize("cut", [60, 95, 100])
def test_belief_does_not_depend_on_later_frames(cut):
    import torch
    m = fake_move()
    t = real.track(m, np.random.default_rng(0))
    u = t.copy()
    u[cut:] += 0.3
    net = guess.IntentGRU().eval()
    with torch.no_grad():
        a, b = (net(torch.as_tensor(guess.features(x, m.parts))[None])[0][0, :cut] for x in (t, u))
    assert torch.equal(a, b)
    assert np.array_equal(guess.line_probs(t, m.parts, 0.05)[:cut], guess.line_probs(u, m.parts, 0.05)[:cut])
