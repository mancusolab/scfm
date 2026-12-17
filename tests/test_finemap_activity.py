"""Exercise cell-type activity through the public finemap result."""

import jax.numpy as jnp
import numpy as np

from scfm import infer


def test_finemap_reports_activity():
    rng = np.random.default_rng(85)
    X = rng.normal(size=(120, 15))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    Y = X[:, [2]] * [2.0, 0.0, -1.5] + 0.5 * rng.normal(size=(120, 3))
    fit = infer.finemap(Y, X, L=1, max_iter=10, precompile=False)

    assert not {"lfsr", "snp_lfsr", "cs_lfsr"}.intersection(fit._fields)
    assert fit.cs["CSIndex"].unique().tolist() == [1]
    assert fit.p_i.shape == fit.active_cell_types.shape == (1, 3)
    assert fit.active_cell_types.dtype == bool
    expected, active = infer.active_cell_types(fit.prior.var_b)
    np.testing.assert_allclose(fit.p_i, expected)
    np.testing.assert_allclose(fit.p_i.sum(axis=1), 1.0)
    np.testing.assert_array_equal(fit.active_cell_types, active)
    np.testing.assert_array_equal(fit.active_cell_types, [[True, False, True]])


def test_activity_alignment_after_reordering_and_filtering(monkeypatch):
    # The second-largest effect fails purity. The smallest is filtered by
    # covariance magnitude. CSIndex 3 must still map to row 2 of the result.
    def fixed_fit(Y, X, post, prior):
        cov = jnp.array([[[0., 0.], [0., 1.]], [[4., 0.], [0., 0.]],
                         [[0.001, 0.], [0., 0.]], [[2., 0.], [0., 0.]]])
        prob = jnp.array([[0., 1.], [1., 0.], [1., 0.], [0.5, 0.5]])
        return 0.0, post._replace(prob=prob), prior._replace(var_b=cov)

    monkeypatch.setattr(infer, "_fit_model", fixed_fit)
    X = np.array([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]])
    fit = infer.finemap(X, X, L=4, max_iter=1, precompile=False, check_null_threshold=None)
    assert fit.l_order.tolist() == [1, 3, 0]
    assert fit.cs["CSIndex"].unique().tolist() == [1, 3]
    np.testing.assert_allclose(fit.p_i, [[1., 0.], [np.nan, np.nan], [0., 1.]])
    np.testing.assert_array_equal(fit.active_cell_types, [[True, False], [False, False], [False, True]])


def test_null_effect_has_no_activity_even_for_single_snp():
    # A single SNP passes purity even when the null check suppresses the effect.
    X = np.array([[-1.], [1.], [-1.], [1.]])
    fit = infer.finemap(X, X, L=1, max_iter=1, precompile=False, check_null_threshold=np.inf)
    assert fit.p_i.shape == (1, 1)
    assert np.isnan(fit.p_i).all()
    assert not fit.active_cell_types.any()


def test_empty_credible_sets_have_no_activity():
    X = np.array([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]])
    fit = infer.finemap(X, X, L=1, max_iter=1, precompile=False, check_null_threshold=None)
    assert fit.cs.empty
    assert fit.p_i.shape == fit.active_cell_types.shape == (1, 2)
    assert np.isnan(fit.p_i).all()
    assert not fit.active_cell_types.any()
