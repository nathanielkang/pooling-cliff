"""Core simulation for multi-source regression phase-transition experiments."""

from __future__ import annotations

import numpy as np
from scipy import stats


def theoretical_threshold_balanced(K: int, d: int, n: int, sigma: float = 1.0) -> float:
    """Balanced-sample threshold from Corollary (balanced K sources)."""
    return sigma * K / np.sqrt(K - 1) * np.sqrt(d / n)


def run_single_trial(
    K: int,
    n_total: int,
    d: int,
    mu: float,
    sigma: float = 1.0,
    seed: int = 0,
    C_tau: float = 2.0,
    n_test: int = 3000,
) -> dict[str, float]:
    """
    K-source Gaussian location model with squared loss and explicit intercept.

    Returns mean excess risks (global, local, threshold rule) averaged over sources.
    """
    rng = np.random.default_rng(seed)
    nk = n_total // K
    theta_star = np.zeros(d)
    theta_star[0] = 1.0 / np.sqrt(d)
    intercepts = np.linspace(-mu, mu, K)

    X_sources, Y_sources = [], []
    theta_locals = []
    for k in range(K):
        X = rng.standard_normal((nk, d))
        eps = sigma * rng.standard_normal(nk)
        Y = intercepts[k] + X @ theta_star + eps
        X_aug = np.column_stack([np.ones(nk), X])
        X_sources.append(X)
        Y_sources.append(Y)
        theta_locals.append(np.linalg.lstsq(X_aug, Y, rcond=None)[0])

    X_pool = np.vstack(X_sources)
    Y_pool = np.concatenate(Y_sources)
    X_pool_aug = np.column_stack([np.ones(len(Y_pool)), X_pool])
    theta_pool = np.linalg.lstsq(X_pool_aug, Y_pool, rcond=None)[0]
    delta_star = theoretical_threshold_balanced(K, d, n_total, sigma)
    bayes_risk = sigma**2

    excess = {"global": [], "local": [], "detector": []}
    for k in range(K):
        X_t = rng.standard_normal((n_test, d))
        eps_t = sigma * rng.standard_normal(n_test)
        Y_true = intercepts[k] + X_t @ theta_star + eps_t
        X_t_aug = np.column_stack([np.ones(n_test), X_t])

        mse_global = np.mean((Y_true - X_t_aug @ theta_pool) ** 2)
        mse_local = np.mean((Y_true - X_t_aug @ theta_locals[k]) ** 2)
        excess_global = max(mse_global - bayes_risk, 0.0)
        excess_local = max(mse_local - bayes_risk, 0.0)

        emp_wass = [
            stats.wasserstein_distance(Y_sources[k], Y_sources[l])
            for l in range(K)
            if l != k
        ]
        max_wass = max(emp_wass)
        excess_detect = excess_local if max_wass > C_tau * delta_star else excess_global

        excess["global"].append(excess_global)
        excess["local"].append(excess_local)
        excess["detector"].append(excess_detect)

    return {key: float(np.mean(vals)) for key, vals in excess.items()}


def wasserstein_estimation_error(
    K: int,
    n_total: int,
    d: int,
    mu: float,
    sigma: float = 1.0,
    seed: int = 0,
) -> float:
    """Absolute error of empirical max pairwise Wasserstein vs population value."""
    nk = n_total // K
    theta_star = np.zeros(d)
    theta_star[0] = 1.0 / np.sqrt(d)
    intercepts = np.linspace(-mu, mu, K)
    true_max_wass = abs(intercepts[0] - intercepts[-1])

    rng = np.random.default_rng(seed)
    Ys = []
    for k in range(K):
        X = rng.standard_normal((nk, d))
        eps = sigma * rng.standard_normal(nk)
        Ys.append(intercepts[k] + X @ theta_star + eps)

    mw = 0.0
    for a in range(K):
        for b in range(a + 1, K):
            mw = max(mw, stats.wasserstein_distance(Ys[a], Ys[b]))
    return abs(mw - true_max_wass)
