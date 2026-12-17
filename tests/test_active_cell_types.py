import numpy as np
import pytest

from scfm.infer import active_cell_types


def _rank_one(u, scale=1.0, noise=1e-6):
    u = np.asarray(u, dtype=float)
    return scale * np.outer(u, u) + noise * np.eye(u.size)


def test_shared_effect_is_active_everywhere():
    k = 5
    p, active = active_cell_types(_rank_one(np.ones(k)))
    assert p.shape == (1, k)
    np.testing.assert_allclose(p[0], np.full(k, 1.0 / k), atol=1e-6)
    assert active.all()


def test_specific_effect_is_active_in_one_cell_type():
    k = 5
    u = np.zeros(k)
    u[2] = 1.0
    p, active = active_cell_types(_rank_one(u))
    assert active[0].tolist() == [False, False, True, False, False]
    assert p[0, 2] == pytest.approx(1.0, abs=1e-6)


def test_partially_shared_effect_and_sign():
    # opposite signs in the two active cell types: the loading ignores the sign
    u = np.array([1.0, -1.0, 0.0, 0.0])
    p, active = active_cell_types(_rank_one(u))
    assert active[0].tolist() == [True, True, False, False]
    np.testing.assert_allclose(p[0], [0.5, 0.5, 0.0, 0.0], atol=1e-6)


def test_batch_matches_reference_rule():
    rng = np.random.default_rng(0)
    L, k = 6, 9
    A = rng.normal(size=(L, k, k))
    var_b = A @ np.swapaxes(A, 1, 2)
    p, active = active_cell_types(var_b)
    assert p.shape == active.shape == (L, k)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    for l in range(L):
        u1 = np.linalg.eigh(var_b[l])[1][:, -1]
        np.testing.assert_allclose(p[l], u1**2 / np.sum(u1**2))
        assert (active[l] == (p[l] >= 1.0 / (2.0 * k))).all()


def test_threshold_and_shape_check():
    u = np.array([3.0, 1.0, 1.0])
    _, default = active_cell_types(_rank_one(u))
    _, strict = active_cell_types(_rank_one(u), threshold=0.5)
    assert default[0].tolist() == [True, False, False]
    assert strict[0].tolist() == [True, False, False]
    _, loose = active_cell_types(_rank_one(u), threshold=0.05)
    assert loose[0].all()
    with pytest.raises(ValueError):
        active_cell_types(np.ones((2, 3, 4)))
