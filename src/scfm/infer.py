from functools import partial
from typing import NamedTuple, Tuple

import numpy as np
import pandas as pd

import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.numpy.linalg as jnpla
import jax.random as rdm
import jax.scipy.linalg as jspla
import jax.scipy.stats as stats

from jaxtyping import Array, ArrayLike

from . import log
from .divergences import kl_single_effect
from .params import PosteriorParams, PriorParams


# Numerical precision is configurable via environment variables (read once at import,
# because jax_enable_x64 must be set before any array is created).
#   SCFM_X64=1 (default) -> float64 + "highest" matmul precision (accurate, slower).
#   SCFM_X64=0           -> float32 + "high" matmul precision (>=~2x faster, esp. on GPU;
#                           may slightly change PIP/CS/LFSR — benchmark before relying on it).
#   SCFM_MATMUL_PRECISION overrides the matmul precision explicitly if set.
import os as _os

_SCFM_ENABLE_X64 = _os.environ.get("SCFM_X64", "1").strip().lower() not in ("0", "false", "no", "")
_SCFM_MATMUL_PRECISION = _os.environ.get(
    "SCFM_MATMUL_PRECISION", "highest" if _SCFM_ENABLE_X64 else "high"
)
jax.config.update("jax_enable_x64", _SCFM_ENABLE_X64)
jax.config.update("jax_default_matmul_precision", _SCFM_MATMUL_PRECISION)


class _LResult(NamedTuple):
    resid: Array
    X: Array
    Y: Array
    post: PosteriorParams
    prior: PriorParams


class SCFMResult(NamedTuple):
    """
    priors: the final prior parameter for the inference
    posteriors: the final posterior parameter for the inference
    pip_all: the PIP for each SNP across L credible sets
    pip_cs: the PIP across credible sets that are not pruned
    cs: the credile sets output after filtering on purity
    alphas: the full credible sets before filtering on purity
    elbo: the final ELBO
    elbo_increase: A boolean to indicate whether ELBO increases during the optimizations
    l_order: the orginal order that scfm infers
    lfsr: the local false sign rate at each SNP for each cell type
    snp_lfsr: the local false sign rate at SNP for each cell type in CS
    cs_lfsr: the local false sign rate for each CS 
    """

    prior: PriorParams
    post: PosteriorParams
    pip_all: Array
    pip_cs: Array
    cs: pd.DataFrame
    alphas: pd.DataFrame
    elbo: Array
    elbo_increase: bool
    l_order: Array
    lfsr: Array
    snp_lfsr: pd.DataFrame
    cs_lfsr: pd.DataFrame


@jax.jit
def _update_lth_params(
    R_l: Array, X: Array, post: PosteriorParams, prior: PriorParams, l_index: int
) -> tuple[PriorParams, PosteriorParams]:
    """
    Update the parameters for the l-th effect
    
    Args:
        R_l: Residual matrix
        X: Design matrix
        post: Posterior parameters
        prior: Prior parameters
        l_index: Index of the effect to update
        
    Returns:
        Updated prior and posterior parameters
    """
    n, k = R_l.shape
    n, p = X.shape

    # Precompute sum of squares for each SNP
    XtX = jnp.sum(X * X, axis=0)  # Shape: (p,)

    # Calculate precisions from covariances
    prior_prec = jnpla.inv(prior.var_b[l_index])  # Shape: (k,k)
    resid_prec = jnpla.inv(prior.resid_var)       # Shape: (k,k)

    # Calculate posterior covariance for each SNP
    post_cov = jnpla.inv(resid_prec * XtX[:, jnp.newaxis, jnp.newaxis] + prior_prec)  # Shape: (p,k,k)
    
    # Calculate X^T R Σ^-1 term
    rTXSigInv = (resid_prec @ R_l.T) @ X  # Shape: (k,p)
    
    # Calculate posterior mean for each SNP
    post_mean = jnp.einsum("pkq,qp->pk", post_cov, rTXSigInv)  # Shape: (p,k)

    # Calculate posterior inclusion probabilities
    alpha = jax.nn.softmax(
        jnp.log(prior.prob) - stats.multivariate_normal.logpdf(post_mean, jnp.zeros(k), post_cov)
    )  # Shape: (p,)

    # Update prior effect size covariance
    post_mean_sq = jnp.einsum("pk,pq->pkq", post_mean, post_mean) + post_cov  # Shape: (p,k,k)
    prior_covar_b = jnp.einsum("p,pkq->kq", alpha, post_mean_sq)  # Shape: (k,k)

    # Update prior parameters
    prior = prior._replace(
        var_b=prior.var_b.at[l_index].set(prior_covar_b),
    )

    # Update posterior parameters
    post = PosteriorParams(
        prob=post.prob.at[l_index].set(alpha),
        mean_b=post.mean_b.at[l_index, :, :].set(post_mean),
        var_b=post.var_b.at[l_index].set(post_cov),
    )

    return prior, post


@jax.jit
def _update_resid_covar(Y: Array, X: Array, post: PosteriorParams, prior: PriorParams) -> PriorParams:
    """
    Update the residual covariance matrix based on current posteriors
    
    Args:
        Y: Observed phenotype matrix
        X: Design matrix
        post: Posterior parameters
        prior: Prior parameters
        
    Returns:
        Updated prior parameters with new residual variance
    """
    n, p = X.shape

    # Calculate expected effect sizes across all L effects
    # E_Q(B) = sum_l alpha_l * mu_l
    B = jnp.einsum("lp,lpk->pk", post.prob, post.mean_b)  # Shape: (p,k)

    # Calculate predicted values
    pred = X @ B  # Shape: (n,k)
    
    # Calculate second moment of effects
    # E_Q[B^T B] includes both mean and variance components
    M = jnp.einsum("lpk,lpq,lp->pkq", post.mean_b, post.mean_b, post.prob) + jnp.einsum(
        "lp,lpkq->pkq", post.prob, post.var_b
    )  # Shape: (p,k,k)
    
    # Calculate X^T X weighted by second moment
    outer_moment = jnp.einsum("nj,nj,jkq->kq", X, X, M) + pred.T @ pred  # Shape: (k,k)

    # Compute terms for residual variance update
    term1 = Y.T @ Y                 # Y^T Y
    term2 = -2 * Y.T @ pred         # -2Y^T X E[B]
    term3 = outer_moment            # E[B^T X^T X B]

    # Updated residual variance
    resid_var = (term1 + term2 + term3) / n

    # Create updated prior
    prior = prior._replace(
        resid_var=resid_var,
    )

    return prior


@jax.jit
def expected_loglikelihood(Y: Array, X: Array, post: PosteriorParams, prior: PriorParams) -> float:
    """
    Calculate the expected log-likelihood given current parameters
    
    Args:
        Y: Observed phenotype matrix
        X: Design matrix
        post: Posterior parameters
        prior: Prior parameters
        
    Returns:
        Expected log-likelihood value
    """
    n, p = X.shape
    L, p, k = post.mean_b.shape

    # Calculate expected effect sizes: E_Q(B)
    B = jnp.einsum("lp,lpk->pk", post.prob, post.mean_b)  # Shape: (p,k)

    # Calculate predictions
    pred = X @ B  # Shape: (n,k)
    
    # Calculate second moments including both means and variances
    M = jnp.einsum("lpk,lpq->lpkq", post.mean_b, post.mean_b) + post.var_b  # Shape: (L,p,k,k)
    
    # Calculate outer moment term
    outer_moment = jnp.einsum("nj,nj,lj,ljkq->kq", X, X, post.prob, M) + pred.T @ pred  # Shape: (k,k)
    
    # Solve linear systems with residual precision matrix
    inv_prec_Yt = jspla.solve(prior.resid_var, Y.T, assume_a="pos")  # Shape: (k,n)
    inv_prec_outer_moment = jspla.solve(prior.resid_var, outer_moment, assume_a="pos")  # Shape: (k,k)
    
    # Calculate log-likelihood
    ll = -0.5 * (
        (
            jnp.sum(inv_prec_Yt * Y.T)               # tr(Σ⁻¹ Y'Y)
            - 2 * jnp.sum(inv_prec_Yt * pred.T)      # -2tr(Σ⁻¹ Y'X E[B])
            + jnp.trace(inv_prec_outer_moment)       # tr(Σ⁻¹ E[B'X'XB])
        )
        + k * jnp.log(2 * jnp.pi)                   # Constant term from multivariate normal
        + n * jnpla.slogdet(prior.resid_var)[1]     # Log determinant term
    )

    return ll


@jax.jit
def _compute_elbo(Y: Array, X: Array, post: PosteriorParams, prior: PriorParams) -> Array:
    """
    Compute Evidence Lower Bound (ELBO) for variational inference
    
    Args:
        Y: Observed phenotype matrix
        X: Design matrix
        post: Posterior parameters
        prior: Prior parameters
        
    Returns:
        Current ELBO value
    """
    # Compute expected log-likelihood
    ll = expected_loglikelihood(Y, X, post, prior)
    
    # Compute KL divergence between posterior and prior
    kl = kl_single_effect(prior, post)

    # ELBO = Expected log-likelihood - KL divergence
    cur_elbo = ll - kl

    return cur_elbo


def _fit_lth_effect(l_index, params: _LResult) -> _LResult:
    # `l_index` is the traced fori_loop index (not static), so dynamic indexing is used.
    # This body performs the same two-step SER update as two `_update_lth_params` calls
    # (update the prior from the current posterior, then the posterior from the new prior),
    # but computes the prior-independent terms (XtX, resid_prec, rTXSigInv, base) only once.
    resid, X, Y, post, prior = params
    n, k = resid.shape

    # Add back the contribution of the l-th effect to get the current residual
    resid_l = resid + X @ (post.mean_b[l_index, :, :] * post.prob[l_index, :, jnp.newaxis])

    # Terms shared across both update steps (independent of prior.var_b[l_index])
    XtX = jnp.sum(X * X, axis=0)                       # (p,)
    resid_prec = jnpla.inv(prior.resid_var)           # (k,k)
    rTXSigInv = (resid_prec @ resid_l.T) @ X          # (k,p)
    base = resid_prec * XtX[:, jnp.newaxis, jnp.newaxis]  # (p,k,k)
    zero_k = jnp.zeros(k)

    def _ser(prior_prec):
        post_cov = jnpla.inv(base + prior_prec)                         # (p,k,k)
        post_mean = jnp.einsum("pkq,qp->pk", post_cov, rTXSigInv)       # (p,k)
        alpha = jax.nn.softmax(
            jnp.log(prior.prob) - stats.multivariate_normal.logpdf(post_mean, zero_k, post_cov)
        )                                                              # (p,)
        return post_cov, post_mean, alpha

    # Step 1: update the prior effect covariance from the current posterior
    post_cov1, post_mean1, alpha1 = _ser(jnpla.inv(prior.var_b[l_index]))
    post_mean_sq = jnp.einsum("pk,pq->pkq", post_mean1, post_mean1) + post_cov1  # (p,k,k)
    new_var_b = jnp.einsum("p,pkq->kq", alpha1, post_mean_sq)                    # (k,k)

    # Step 2: update the posterior using the new prior
    post_cov2, post_mean2, alpha2 = _ser(jnpla.inv(new_var_b))

    prior = prior._replace(var_b=prior.var_b.at[l_index].set(new_var_b))
    post = PosteriorParams(
        prob=post.prob.at[l_index].set(alpha2),
        mean_b=post.mean_b.at[l_index, :, :].set(post_mean2),
        var_b=post.var_b.at[l_index].set(post_cov2),
    )

    # Update residual for next effect by subtracting the contribution of the current effect
    resid = resid_l - X @ (post_mean2 * alpha2[:, jnp.newaxis])

    return _LResult(resid, X, Y, post, prior)


@jax.jit
def _fit_model(
    Y: Array, X: Array, post: PosteriorParams, prior: PriorParams
) -> tuple[Array, PosteriorParams, PriorParams]:
    L, p, k = post.mean_b.shape

    # Compute residuals and update model
    resid = Y - X @ jnp.einsum("lp,lpk->pk", post.prob, post.mean_b)

    init_params = _LResult(resid, X, Y, post, prior)

    # Apply each effect update
    _, _, _, post, prior = lax.fori_loop(0, L, _fit_lth_effect, init_params)

    # update prior (i.e. resid_var)
    prior = _update_resid_covar(Y, X, post, prior)

    # compute ELBO
    elbo = _compute_elbo(Y, X, post, prior)

    return elbo, post, prior


@jax.jit
def _reorder_l(prior: PriorParams, post: PosteriorParams) -> Tuple[PriorParams, PosteriorParams, Array]:
    frob_norm = jnp.sum(jnp.linalg.svd(prior.var_b, compute_uv=False), axis=1)

    # we want to reorder them based on the Frobenius norm
    l_order = jnp.argsort(-frob_norm)

    # priors effect_covar
    prior = prior._replace(var_b=prior.var_b[l_order])

    post = post._replace(prob=post.prob[l_order], mean_b=post.mean_b[l_order], var_b=post.var_b[l_order])

    return prior, post, l_order


@jax.jit
def make_pip(alpha: ArrayLike) -> Array:
    """The function to calculate posterior inclusion probability (PIP).

    Args:
        alpha: :math:`L \\times p` matrix that contains posterior probability for SNP to be causal
            (i.e., :math:`\\alpha` in :ref:`Model`).

    Returns:
        :py:obj:`Array`: :math:`p \\times 1` vector for the posterior inclusion probability.

    """

    pip = -jnp.expm1(jnp.sum(jnp.log1p(-alpha), axis=0))

    return pip


def compute_marginal_pvalues(X: ArrayLike, Y: ArrayLike) -> Array:
    """Per-SNP, per-cell-type marginal association p-values via Z-scores.

    Computes Pearson correlation between each SNP and each trait, converts
    to a t-statistic, and returns two-sided p-values.

    Args:
        X: (N, p) genotype matrix.
        Y: (N, k) phenotype matrix.

    Returns:
        (p, k) matrix of two-sided p-values.
    """
    import numpy as np
    from scipy import stats as sp_stats

    X_np = np.asarray(X)
    Y_np = np.asarray(Y)
    N = X_np.shape[0]

    X_centered = X_np - X_np.mean(axis=0, keepdims=True)
    Y_centered = Y_np - Y_np.mean(axis=0, keepdims=True)

    eps = 1e-30
    X_std = X_centered / (np.sqrt(np.sum(X_centered**2, axis=0, keepdims=True)) + eps)
    Y_std = Y_centered / (np.sqrt(np.sum(Y_centered**2, axis=0, keepdims=True)) + eps)

    corr = X_std.T @ Y_std  # (p, k)
    t_stat = corr * np.sqrt((N - 2) / (1 - corr**2 + eps))
    pvals = 2 * sp_stats.t.sf(np.abs(t_stat), df=N - 2)  # (p, k)

    return jnp.array(pvals)


def make_cs(
    alpha: ArrayLike,
    X: ArrayLike,
    threshold: float = 0.9,
    purity: float = 0.5,
    max_select: int = 500,
    seed: int = 12345,
) -> Tuple[pd.DataFrame, pd.DataFrame, Array, Array]:
    """
    Create credible sets from posterior probabilities
    
    Args:
        alpha: L by p matrix contains posterior probability for SNP to be causal
        X: genotype matrix
        threshold: probability threshold for credible set inclusion (default 0.9)
        purity: the minimum pairwise correlation across SNPs to be eligible as output credible set
        max_select: the maximum number of selected SNP to compute purity
        seed: random seed for reproducibility

    Returns:
        :py:obj:`Tuple[pd.DataFrame, pd.DataFrame, Array, Array]`: A tuple of
            1. credible set (:py:obj:`pd.DataFrame`) after pruning for purity
            2. full credible set (:py:obj:`pd.DataFrame`) before pruning for purity
            3. PIPs (:py:obj:`Array`) across all L credible sets
            4. PIPs (:py:obj:`Array`) across credible sets that are not pruned
    """
    # Initialize random key
    rng_key = rdm.PRNGKey(seed)
    L, p = alpha.shape
    N, _ = X.shape
    
    # Convert alpha to a dataframe for easier processing
    alpha_np = jnp.asarray(alpha).T  # Make sure it's a JAX array and transpose
    t_alpha = pd.DataFrame(alpha_np)
    t_alpha['index'] = jnp.arange(p)
    
    # Initialize output dataframes
    cs_list = []
    full_alphas = pd.DataFrame({'SNPIndex': jnp.arange(p)})
    
    # Pre-calculate PIPs to avoid redundant computation
    pip_all = make_pip(alpha)
    
    # Process each credible set
    for ldx in range(L):
        # Sort SNPs by their alpha values for this effect
        tmp_df = pd.DataFrame({
            'SNPIndex': jnp.arange(p),
            'alpha': alpha_np[:, ldx],
        }).sort_values('alpha', ascending=False).reset_index(drop=True)
        
        # Calculate cumulative sum and find threshold crossing
        tmp_df['c_alpha'] = tmp_df['alpha'].cumsum()
        n_row = tmp_df[tmp_df['c_alpha'] < threshold].shape[0]
        
        # Handle edge case where all SNPs are needed
        last_idx = n_row if n_row == tmp_df.shape[0] else n_row + 1
        
        # Create CS for this effect (1-based index)
        tmp_cs = tmp_df.iloc[:last_idx].copy()
        tmp_cs['CSIndex'] = ldx + 1
        
        # Update tracking for full alphas dataframe
        in_cs = pd.Series(0, index=range(p))
        in_cs.iloc[tmp_df.iloc[:last_idx]['SNPIndex'].values] = 1
        full_alphas[f"in_cs_l{ldx + 1}"] = in_cs.values
        full_alphas[f"alpha_l{ldx + 1}"] = alpha_np[:, ldx]
        
        # For purity calculation, convert to integer indices
        snp_idx = tmp_cs['SNPIndex'].values.astype("int64")
        
        # Check if we need to subsample SNPs for purity calculation
        if len(snp_idx) > max_select:
            rng_key, subkey = rdm.split(rng_key)
            snp_idx = rdm.choice(subkey, snp_idx, shape=(max_select,), replace=False)
        
        # Calculate linkage disequilibrium and purity
        if len(snp_idx) > 1:  # Only calculate purity if we have multiple SNPs
            ld_X = X[:, snp_idx]
            # Optimize LD calculation for efficiency
            ld = jnp.einsum("jk,jm->km", ld_X, ld_X) / N
            # Minimum absolute correlation as purity measure
            avg_corr = jnp.min(jnp.abs(ld - jnp.eye(ld.shape[0])) + jnp.eye(ld.shape[0]))
        else:
            # If only one SNP, purity is perfect
            avg_corr = 1.0
            
        full_alphas[f"purity_l{ldx + 1}"] = avg_corr
        
        # Add to CS if purity threshold is met
        if avg_corr > purity:
            cs_list.append(tmp_cs)
            full_alphas[f"kept_l{ldx + 1}"] = 1
        else:
            full_alphas[f"kept_l{ldx + 1}"] = 0
    
    # Combine all credible sets
    if cs_list:
        cs = pd.concat(cs_list, ignore_index=True)
        # Calculate PIP for credible sets that passed purity
        cs_indices = jnp.array(cs['CSIndex'].unique().astype(int) - 1)
        pip_cs = make_pip(alpha[cs_indices]) if len(cs_indices) > 0 else jnp.zeros_like(pip_all)
        
        # Add PIPs to credible sets (single gather instead of per-row device indexing)
        cs_snp_idx = jnp.asarray(cs['SNPIndex'].to_numpy())
        cs['pip_all'] = np.asarray(pip_all[cs_snp_idx])
        cs['pip_cs'] = np.asarray(pip_cs[cs_snp_idx])
        
        # Check for duplicated SNPs across credible sets
        n_snp_cs = cs.SNPIndex.values.astype(int)
        n_snp_cs_unique = jnp.unique(n_snp_cs)
        if len(n_snp_cs) != len(n_snp_cs_unique):
            log.logger.warning(
                "Same SNPs appear in different credible set, which is very unusual."
                + " You may want to check this gene in details."
            )
    else:
        # Create empty dataframe with correct columns if no CS passed purity
        cs = pd.DataFrame(columns=["CSIndex", "SNPIndex", "alpha", "c_alpha", "pip_all", "pip_cs"])
        pip_cs = jnp.zeros_like(pip_all)
    
    # Add PIPs to full alphas dataframe
    full_alphas["pip_all"] = pip_all
    full_alphas["pip_cs"] = pip_cs
    
    return cs, full_alphas, pip_all, pip_cs


# Define calculate lsfr
@jax.jit
def _compute_clfsr(post: PosteriorParams) -> Array:
    # pull marginal posterior SDs
    posterior_std = jnp.sqrt(jnp.diagonal(post.var_b, axis1=-2, axis2=-1))

    # calculate negative probabilities
    cdf = stats.norm.cdf(0.0, loc=post.mean_b, scale=posterior_std)
    sf = stats.norm.sf(0.0, loc=post.mean_b, scale=posterior_std)

    # 1 - max(p, 1 - p) == min(p, 1 - p)
    return jnp.minimum(sf, cdf)


def active_cell_types(prior_var_b: ArrayLike, threshold: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identify the cell types in which each effect is active.

    For effect l with prior effect covariance V_l (k x k), let u_1 be the leading
    eigenvector of V_l. The loading of cell type i is p_i = u_1[i]^2, normalised to
    sum to one over cell types, and cell type i is active when p_i >= threshold.

    Args:
        prior_var_b: Prior effect covariances, shape (L, k, k) or (k, k); for a fit
            returned by `finemap` this is `result.prior.var_b`, where row l is the
            effect with CSIndex l + 1.
        threshold: Loading at or above which a cell type is active. Default 1 / (2k),
            half of the loading each cell type has under a fully shared effect.

    Returns:
        p: Loadings p_i, shape (L, k); each row sums to one.
        active: Boolean array, shape (L, k); True where the cell type is active.

    The loadings only describe effects that carry signal. An effect removed by the
    null check has V_l = eps * I, whose leading eigenvector is arbitrary, so read the
    result only for effects that form a credible set.
    """
    var_b = np.asarray(prior_var_b, dtype=float)
    if var_b.ndim == 2:
        var_b = var_b[np.newaxis]
    if var_b.ndim != 3 or var_b.shape[-1] != var_b.shape[-2]:
        raise ValueError(f"prior_var_b must have shape (L, k, k) or (k, k), got {var_b.shape}")
    k = var_b.shape[-1]
    if threshold is None:
        threshold = 1.0 / (2.0 * k)

    # eigh returns eigenvalues in ascending order, so the last column is u_1
    _, eigvecs = np.linalg.eigh(var_b)
    p = eigvecs[..., -1] ** 2
    total = p.sum(axis=-1, keepdims=True)
    p = np.divide(p, total, out=np.zeros_like(p), where=total > 0)

    return p, p >= threshold


# Function to check if precompilation has been done
def _check_precompilation():
    import os
    flag_file = os.path.expanduser("~/.scfm/precompiled")
    return os.path.exists(flag_file)


@partial(jax.jit, static_argnums=(2,))
def _per_effect_log_marginal(post: PosteriorParams, prior: PriorParams, l_index: int) -> Array:
    """
    Per-effect log marginal under uniform SNP prior, mirroring mvSuSiE's
    `BayesianMultivariateRegression$loglik` + `multivariate_lbf`:
      lbf[j] = logN(bhat[j]; 0, S[j] + U) - logN(bhat[j]; 0, S[j])
      logmarg = log_sum_exp(lbf - log p)        # uniform prior_weights = 1/p
    Equals loglik(U) - loglik(U=0) since loglik(U=0) = 0 under this normalization.
    """
    bhat = post.mean_b[l_index]                 # (p, k)
    S = post.var_b[l_index]                     # (p, k, k)
    U = prior.var_b[l_index]                    # (k, k)
    p, k = bhat.shape
    zero = jnp.zeros(k)
    lbf = (stats.multivariate_normal.logpdf(bhat, zero, S + U)
         - stats.multivariate_normal.logpdf(bhat, zero, S))
    return jax.scipy.special.logsumexp(lbf - jnp.log(p))


def _one_effect_log_marginal(bhat: Array, S: Array, U: Array) -> Array:
    """Per-effect log marginal for a single effect (see _per_effect_log_marginal)."""
    p, k = bhat.shape
    zero = jnp.zeros(k)
    lbf = (stats.multivariate_normal.logpdf(bhat, zero, S + U)
         - stats.multivariate_normal.logpdf(bhat, zero, S))
    return jax.scipy.special.logsumexp(lbf - jnp.log(p))


@jax.jit
def _all_effect_log_marginal(post: PosteriorParams, prior: PriorParams) -> Array:
    """Vectorized `_per_effect_log_marginal` over all L effects -> (L,) array.

    Compiles once and returns every effect's log marginal in a single call, so the
    per-iteration null check needs only one device->host sync instead of L.
    """
    return jax.vmap(_one_effect_log_marginal)(post.mean_b, post.var_b, prior.var_b)


@jax.jit
def _apply_null_kill(
    prior: PriorParams, post: PosteriorParams, kill: Array
) -> Tuple[PriorParams, PosteriorParams]:
    """Zero out every effect flagged in the boolean mask `kill` (shape (L,)).

    Reproduces the per-effect `.at[l].set(...)` writes of the null check for all
    flagged effects at once: V_l = eps*I, alpha_l = uniform, mean_l = 0, cov_l = eps*I.
    """
    L, p, k = post.mean_b.shape
    eps_kk = jnp.eye(k) * 1e-20
    uniform_p = jnp.ones(p) / p

    prior = prior._replace(
        var_b=jnp.where(kill[:, None, None], eps_kk, prior.var_b),
    )
    post = post._replace(
        prob=jnp.where(kill[:, None], uniform_p, post.prob),
        mean_b=jnp.where(kill[:, None, None], 0.0, post.mean_b),
        var_b=jnp.where(kill[:, None, None, None], eps_kk, post.var_b),
    )
    return prior, post


def finemap(
    Y: ArrayLike,
    X: ArrayLike,
    L: int,
    prior_var: float = 1e-3,
    tol: float = 1e-3,
    max_iter: int = 100,
    no_reorder: bool = False,
    precompile: bool = True,
    prior_covar_filter: float = 2,
    prior_covar_filter_mode: str = "trace",
    check_null_threshold: float = 0,
    check_null_method: str = "per_effect_lbf",
    verbose: bool = False,
):
    """
    Perform fine-mapping inference using SCFM

    Args:
        Y: Phenotype matrix of shape (n_samples, n_traits)
        X: Genotype matrix of shape (n_samples, n_snps)
        L: Number of causal effects to model
        prior_var: Initial prior variance for effect sizes
        tol: Convergence tolerance for ELBO
        max_iter: Maximum number of iterations
        no_reorder: If True, skip reordering of effects by magnitude
        precompile: If True (default), perform precompilation when needed to improve performance
                    Set to False to skip precompilation (useful for batch jobs)
        prior_covar_filter: If provided, filter effects where log(norm_l1) - log(norm_lj) > threshold
        prior_covar_filter_mode: "trace" uses trace(prior.var_b[l]) (default, backward compatible);
                                 "max_diag" uses max(diag(prior.var_b[l])) to avoid penalizing
                                 cell-type-specific effects
        check_null_threshold: Per-effect null-comparison threshold applied after each outer
                              iteration; if the null-comparison log-quantity is < threshold,
                              the effect is zeroed (V_l = epsilon*I and post zeroed) so it
                              stays suppressed in subsequent iterations. Default 0 enables the
                              filter at the canonical mvSuSiE setting (kill if log-BF <= 0).
                              Pass None to disable.
        check_null_method: How to compute the null-comparison quantity.
                           "per_effect_lbf" (default) — apples-to-apples with mvSuSiE's
                              `BayesianMultivariateRegression$loglik`: per-SNP multivariate
                              log Bayes factor, softmax-aggregated under uniform prior weights.
                              Equals `loglik(U) - loglik(U=0)`. With threshold=0 this matches
                              mvSuSiE's default (kill effect if its log-BF <= 0).
                           "elbo_delta" (legacy patch) — full-model expected log-likelihood
                              with effect l vs without; threshold lives on the full-data scale,
                              not the per-effect SER scale.
        verbose: If True, print per-iteration diagnostics and section timings. Default False
                 (quiet). The per-iteration prints force device->host syncs, so leaving this
                 off is meaningfully faster for many-iteration runs.

    Returns:
        SCFMResult containing posterior estimates and credible sets
    """
    # Handle precompilation (turned on by default)
    if precompile:
        if not _check_precompilation():
            try:
                print("First-time run: performing precompilation to speed up this and future runs...")
                from .precompile import precompile_scfm
                precompile_scfm()
            except Exception as e:
                print(f"Warning: Precompilation failed: {e}")
                print("Continuing without precompilation. Future performance may be slower.")
    
    # Check dimensions match
    n_y, k = Y.shape
    n_x, p = X.shape
    if n_y != n_x:
        raise ValueError("Number of individuals do not match: " f"Y is {n_y}x{k}, but X is {n_x}x{p}")

    # Initialize model parameters
    prior = PriorParams(
        resid_var=jnp.eye(k),
        prob=jnp.ones(p) / p,
        var_b=jnp.tile(prior_var * jnp.eye(k), (L, 1, 1)),
    )

    post = PosteriorParams(
        mean_b=jnp.zeros((L, p, k)),
        var_b=jnp.eye(k) + jnp.zeros((L, p, k, k)),
        prob=jnp.tile(prior.prob, (L, 1)),
    )

    # Set up for ELBO tracking and convergence
    elbo = -jnp.inf
    elbo_increase = True
    
    # Profiling timers
    import time
    total_iter_time = 0
    
    # Main inference loop
    for train_iter in range(max_iter):
        iter_start = time.time()

        # Update model parameters
        cur_elbo, post, prior = _fit_model(Y, X, post, prior)

        # mvSuSiE-style per-effect null check applied during fitting.
        # Guarded: no-op when check_null_threshold is None (preserves default behavior).
        if check_null_threshold is not None:
            # max diagonal of each effect's prior covariance -> (L,), one sync.
            max_diag = jnp.max(jnp.diagonal(prior.var_b, axis1=-2, axis2=-1), axis=1)
            already_dead = max_diag < 1e-15

            if check_null_method == "per_effect_lbf":
                # Per-effect metric is independent across effects, so the whole L-vector
                # is computed in one jitted/vmapped call and killed in one masked write.
                log_margs = _all_effect_log_marginal(post, prior)  # (L,)
                kill = (~already_dead) & (log_margs < check_null_threshold)
                kill_host = np.asarray(kill)
                if kill_host.any():
                    prior, post = _apply_null_kill(prior, post, kill)
                    if verbose:
                        killed = [int(i) for i in np.nonzero(kill_host)[0]]
                        print(f"  [null-check/per_effect_lbf] iter={train_iter} killed effects {killed}")
            elif check_null_method == "elbo_delta":
                # Legacy path: order-dependent (each test sees prior kills), kept as a
                # sequential loop to preserve exact behavior.
                eps_kk = jnp.eye(k) * 1e-20
                eps_pkk = jnp.tile(eps_kk, (p, 1, 1))
                uniform_p = jnp.ones(p) / p
                zero_pk = jnp.zeros((p, k))
                dead_host = np.asarray(already_dead)
                for l in range(L):
                    if dead_host[l]:
                        continue
                    logL_full = float(expected_loglikelihood(Y, X, post, prior))
                    prior_probe = prior._replace(var_b=prior.var_b.at[l].set(eps_kk))
                    post_probe = post._replace(
                        prob=post.prob.at[l].set(uniform_p),
                        mean_b=post.mean_b.at[l].set(zero_pk),
                        var_b=post.var_b.at[l].set(eps_pkk),
                    )
                    logL_null = float(expected_loglikelihood(Y, X, post_probe, prior_probe))
                    delta = logL_full - logL_null
                    if delta < check_null_threshold:
                        prior = prior_probe
                        post = post_probe
                        if verbose:
                            print(f"  [null-check/elbo_delta] iter={train_iter} effect={l} killed (Δlogl={delta:.4f} < {check_null_threshold})")
            else:
                raise ValueError(
                    f"check_null_method must be 'per_effect_lbf' or 'elbo_delta', got {check_null_method}"
                )

        # Track timing
        iter_end = time.time()
        iter_time = iter_end - iter_start
        total_iter_time += iter_time

        # Report progress
        if verbose:
            print(f"iteration: {train_iter}, time: {iter_time:.4f}s, prior: {prior}")
            print(f"ELBO[{train_iter}] = {cur_elbo}")

        # Check for convergence
        if jnp.fabs(cur_elbo - elbo) < tol:
            if verbose:
                print(f"ELBO has converged. ELBO at the last iteration: {cur_elbo}")
            break

        # Update for next iteration
        elbo = cur_elbo

    # Report timing summary
    if verbose:
        print(f"Total iteration time: {total_iter_time:.4f}s, Average: {total_iter_time/(train_iter+1):.4f}s per iteration")

    # Reorder effects by magnitude
    reorder_start = time.time()
    l_order = jnp.arange(L)
    if not no_reorder:
        prior, post, l_order = _reorder_l(prior, post)
    reorder_time = time.time() - reorder_start
    if verbose:
        print(f"Reordering time: {reorder_time:.4f}s")

    # Apply prior covariance filtering if threshold is provided
    if prior_covar_filter is not None:
        # Handle both multivariate (scFM) and univariate (SuSiE) cases
        # prior.var_b is (L, k, k) for both cases
        diag = jnp.diagonal(prior.var_b, axis1=-2, axis2=-1)  # (L, k)
        if k == 1:
            # Univariate case (SuSiE): var_b is (L, 1, 1), extract scalars
            norms = diag[:, 0]
        elif prior_covar_filter_mode == "max_diag":
            # Max-diagonal mode: use max(diag(prior.var_b[l]))
            # Avoids penalizing cell-type-specific effects
            norms = jnp.max(diag, axis=1)
        else:
            # Default trace mode: use trace(prior.var_b[l])
            norms = jnp.sum(diag, axis=1)

        log_norms = jnp.log10(norms)

        # Calculate differences from the first effect
        log_norm_diff = log_norms[0] - log_norms

        # Find effects that pass the threshold
        valid_effects = jnp.where(log_norm_diff <= prior_covar_filter)[0]

        if verbose:
            mode_str = "univariate (SuSiE)" if k == 1 else f"multivariate (scFM, {prior_covar_filter_mode})"
            print(f"Prior covariance filtering ({mode_str}): keeping {len(valid_effects)} out of {L} effects")
            print(f"Log norm differences: {log_norm_diff}")
            print(f"Threshold: norm_lj < 1/{int(10**prior_covar_filter)} norm_l1")

        # Filter prior and posterior parameters
        prior = prior._replace(var_b=prior.var_b[valid_effects])
        post = post._replace(
            prob=post.prob[valid_effects],
            mean_b=post.mean_b[valid_effects],
            var_b=post.var_b[valid_effects]
        )
        
        # Update l_order to reflect filtering
        l_order = l_order[valid_effects]
    
    # Create credible sets
    cs_start = time.time()
    cs, full_alphas, pip_all, pip_cs = make_cs(
        post.prob,
        X,
        threshold=0.9,
        purity=0.5,
        max_select=500,
        seed=12345,
    )
    cs_time = time.time() - cs_start
    if verbose:
        print(f"Credible set computation time: {cs_time:.4f}s")

    # Calculate LFSR (local false sign rate)
    lfsr_start = time.time()
    
    # Compute LFSR for all SNPs and traits
    clfsr = _compute_clfsr(post)
    min_lfsr = jnp.min(1.0 - post.prob[:, :, jnp.newaxis] * (1.0 - clfsr), axis=0)

    # Create SNP-level LFSR results
    if not cs.empty:
        # Process LFSR for SNPs in credible sets
        snp_lfsr = pd.DataFrame({"SNPIndex": cs["SNPIndex"].unique()})
        snp_indices = snp_lfsr["SNPIndex"].to_numpy()
        matched_rows = min_lfsr[jnp.asarray(snp_indices)]
        column_names = [f"celltype{i}" for i in range(1, k + 1)]
        matched_rows_df = pd.DataFrame(matched_rows, columns=column_names)
        snp_lfsr = pd.concat([snp_lfsr, matched_rows_df], axis=1)
        
        # Compute credible set level LFSR
        cs_lfsr_tmp = pd.merge(cs, snp_lfsr, on="SNPIndex")
        weighted_cols = []
        for celltype in column_names:
            cs_lfsr_tmp[f"weighted_{celltype}"] = cs_lfsr_tmp["alpha"] * cs_lfsr_tmp[celltype]
            weighted_cols.append(f"weighted_{celltype}")
            
        # Group by credible set
        cs_lfsr = cs_lfsr_tmp.groupby("CSIndex")[weighted_cols].sum()
        cs_lfsr = cs_lfsr.rename(columns=lambda col: col.replace("weighted_", ""))
        cs_lfsr.reset_index(inplace=True)
    else:
        # Handle case with no credible sets
        snp_lfsr = pd.DataFrame(columns=["SNPIndex"] + [f"celltype{i}" for i in range(1, k + 1)])
        cs_lfsr = pd.DataFrame(columns=["CSIndex"] + [f"celltype{i}" for i in range(1, k + 1)])
    
    lfsr_time = time.time() - lfsr_start
    if verbose:
        print(f"LFSR computation time: {lfsr_time:.4f}s")
    
    # Return final results    
    return SCFMResult(prior, post, pip_all, pip_cs, cs, full_alphas, elbo, elbo_increase, l_order, min_lfsr, snp_lfsr, cs_lfsr)
