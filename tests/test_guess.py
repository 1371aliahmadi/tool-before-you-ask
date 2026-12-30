import numpy as np
import pytest

from toolhelper import guess, reaches as R
from toolhelper.belief import bayes, decide, go_limit


def test_bayes_by_hand():
    post = bayes([0.5, 0.3, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1])
    assert np.allclose(post, [10 / 30, 18 / 30, 1 / 30, 1 / 30])


def test_decision_by_hand():
    limit = go_limit(saved=0.8, lost=1.5)
    assert limit == pytest.approx(0.652, abs=1e-3)
    p = bayes([0.5, 0.3, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1])
    assert decide(p, limit) == ("ready", (1, 0))            # 0.60 is not enough to go
    assert decide([0.1, 0.7, 0.1, 0.1], limit) == ("go", 1)
    assert decide([0.25] * 4, limit) == ("wait", None)


def test_reach_is_smooth_and_arrives():
    rng = np.random.default_rng(0)
    changed = 0
    for _ in range(400):
        r = R.sample_reach(rng)
        assert np.allclose(r.xy(0.0), r.start) and r.arrive < R.T_TOTAL
        assert np.allclose(r.xy(r.arrive), r.end, atol=1e-6)
        assert np.argmin(np.linalg.norm(r.parts - r.end, axis=1)) == r.target
        t = np.linspace(0, 3, 3001)
        speed = np.linalg.norm(np.diff(r.xy(t), axis=0), axis=1) / 1e-3
        assert speed.max() < 2.5 and np.abs(np.diff(speed)).max() < 0.1     # no jumps
        changed += np.isfinite(r.t_switch)
    assert 0.09 < changed / 400 < 0.21


def test_line_points_to_part():
    parts = R.PARTS
    track = np.linspace(R.HAND_START, parts[3], 40)
    p = guess.line_probs(track, parts, 0.05)
    assert np.allclose(p[0], 0.25) and p[15].argmax() == 3 and p[-1].argmax() == 3


def test_no_future_is_used_and_online_equals_offline():
    import torch
    (r,), tr = R.make_set(1, 5)
    f = guess.features(tr[0], r.parts)
    assert np.allclose(guess.features(tr[0][:30], r.parts), f[:30])
    m = guess.IntentGRU().eval()
    off = torch.softmax(m(torch.as_tensor(f)[None])[0][0], -1).detach().numpy()
    on = guess.OnlineGRU(m, r.parts)
    assert np.allclose([on.step(x) for x in tr[0]], off, atol=1e-5)


def test_learned_order_is_close():
    assert np.abs(R.learn_order("fixed", 11) - R.order_matrix("fixed")).max() < 0.15
