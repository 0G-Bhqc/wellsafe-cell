"""Serial log-cascade fitting and same-feature baselines for WP2-2.

Theorem 2A fixes the order-equivalent aggregation: with per-stage logits
``v_m(x) = beta_m . [1, x]`` and success probability ``prod_m sigma(v_m)``, the
only additive order-equivalent score is ``S_cas = sum_m log sigma(v_m)``.

The staged model is fitted by maximising the exact chain-rule staged-censored
likelihood of `operators.staged_conditional_survival_loglik`; no conditional
independence across stages is assumed.  ``fit_additive_logistic`` is the
same-feature linear baseline B1 required by the anti-strawman protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from .operators import serial_log_cascade_score, staged_conditional_survival_loglik

FEATURE_SPECS_GARCIA: tuple[tuple[str, float], ...] = (
    ("AlphaFold2 pLDDT 25 recycles", +1.0),
    ("MPNN Score", -1.0),
    ("AlphaFold2 PAE", -1.0),
    ("ESMFold pLDDT", +1.0),
    ("AlphaFold3 pLDDT", +1.0),
)

FEATURE_SPECS_B2B: tuple[tuple[str, float], ...] = (
    ("boltz_A_B_lis_score", +1.0),
    ("boltz_A_B_pdockq", +1.0),
    ("boltz_A_B_ipSAE", +1.0),
    ("esm2_binder_LL_car_target", +1.0),
    ("boltz_plddt_binder_none", +1.0),
    ("boltz_autoregwithseq_solublempnn", +1.0),
)

# Gate 0's pre-registered Overath score: AF2 binder pLDDT (+), AF2 interaction
# PAE (-), Boltz-1 ipTM (+).  Overath has a binary binder label only, so a
# "cascade" fit on this table is a one-stage model (see run_coverage_sweep).
FEATURE_SPECS_OVERATH: tuple[tuple[str, float], ...] = (
    ("af2_plddt_binder", +1.0),
    ("af2_pae_interaction", -1.0),
    ("boltz1_iptm_avg", +1.0),
)


def build_features(
    df,
    specs: Sequence[tuple[str, float]] = FEATURE_SPECS_GARCIA,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Sign-orient, median-impute and standardise a feature block.

    Parameters
    ----------
    df:
        Table with one column per ``(name, sign)`` entry in ``specs``.
    specs:
        Ordered ``(column, sign)`` pairs.  ``sign`` encodes the domain prior
        (for example ``-1`` for PAE, where smaller is better).

    Returns
    -------
    X:
        ``float64`` array of shape ``(n_rows, len(specs))``.
    names:
        Column names in the returned order.
    """
    cols = []
    names = []
    for name, sign in specs:
        x = np.asarray(df[name], dtype=np.float64)
        finite = np.isfinite(x)
        if finite.any():
            fill = float(np.median(x[finite]))
        else:
            fill = 0.0
        x = np.where(finite, x, fill)
        cols.append(float(sign) * x)
        names.append(name)
    X = np.column_stack(cols) if cols else np.empty((len(df), 0), dtype=np.float64)
    if X.size:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd > 0.0, sd, 1.0)
        X = (X - mu) / sd
    return X, tuple(names)


@dataclass(frozen=True)
class StagedCascade:
    """Fitted per-stage logistic cascade ``v_m(x) = beta_m . [1, x]``."""

    beta: np.ndarray
    n_stages: int
    feature_names: tuple[str, ...]

    def stage_logits(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.beta.shape[1] - 1:
            raise ValueError("X must have shape (n, n_features) matching the fitted model.")
        Xb = np.column_stack([np.ones(len(X)), X])
        return Xb @ self.beta.T

    def score(self, X: np.ndarray) -> np.ndarray:
        """Theorem 2A score ``S_cas = sum_m log sigma(v_m)`` (higher is better)."""
        return serial_log_cascade_score(self.stage_logits(X))

    def success_prob(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-np.clip(self.stage_logits(X), -50.0, 50.0)))
        return np.prod(p, axis=1)


def fit_staged_cascade(
    X: np.ndarray,
    outcome_stage: np.ndarray,
    n_stages: int,
    l2: float = 1e-3,
    max_iter: int = 3000,
) -> StagedCascade:
    """Fit the staged-censored log-cascade by maximum likelihood.

    ``outcome_stage`` uses the encoding of
    `operators.staged_conditional_survival_loglik`: ``k`` in ``1..M`` is the
    first failed stage and ``M + 1`` is full survival.  Rows with ``k = -1``
    (ambiguous/missing) are excluded from fitting but can still be scored.
    """
    X = np.asarray(X, dtype=np.float64)
    k = np.asarray(outcome_stage)
    if X.ndim != 2:
        raise ValueError("X must be 2D.")
    if k.shape != (len(X),):
        raise ValueError("outcome_stage must have length n.")
    if n_stages < 1:
        raise ValueError("n_stages must be >= 1.")
    keep = (k >= 1) & (k <= n_stages + 1)
    if not keep.any():
        raise ValueError("No usable staged outcomes to fit.")
    Xk = X[keep]
    kk = k[keep].astype(np.int64)
    n, d = Xk.shape
    Xb = np.column_stack([np.ones(n), Xk])
    shape = (n_stages, d + 1)

    def nll(theta: np.ndarray) -> float:
        beta = theta.reshape(shape)
        eta = Xb @ beta.T
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        ll = staged_conditional_survival_loglik(p, kk)
        return float(-np.mean(ll) + l2 * np.sum(beta[:, 1:] ** 2))

    theta0 = np.zeros(n_stages * (d + 1), dtype=np.float64)
    theta0[:: d + 1] = -0.5
    res = minimize(
        nll,
        theta0,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not np.isfinite(res.fun) or int(res.status) == 2:
        # status 2 = abnormal termination (line-search failure).
        raise RuntimeError(f"Staged cascade fit failed: {res.message}")
    beta = res.x.reshape(shape)
    return StagedCascade(beta=beta, n_stages=n_stages, feature_names=())


def fit_additive_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Ridge logistic MLE for the same-feature linear baseline B1.

    Returns the coefficient vector ``(d + 1,)`` including the intercept.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.shape != (len(X),):
        raise ValueError("X must be (n, d) and y must be (n,).")
    if len(np.unique(y)) < 2:
        # Degenerate fold: return a constant predictor (large intercept).
        p = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
        w = np.zeros(X.shape[1] + 1)
        w[0] = np.log(p / (1.0 - p))
        return w
    Xb = np.column_stack([np.ones(len(X)), X])

    def nll(w: np.ndarray) -> float:
        eta = Xb @ w
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + l2 * np.sum(w[1:] ** 2))

    res = minimize(nll, np.zeros(Xb.shape[1]), method="L-BFGS-B")
    if not np.isfinite(res.fun):
        raise RuntimeError(f"Additive logistic fit failed: {res.message}")
    return np.asarray(res.x, dtype=np.float64)


def additive_score(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Linear score ``w_0 + x . w_{1:}`` (higher is better)."""
    X = np.asarray(X, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (X.shape[1] + 1,):
        raise ValueError("Coefficient vector length must be n_features + 1.")
    return w[0] + X @ w[1:]


def worst_rank_score(stage_logits: np.ndarray) -> np.ndarray:
    """BoltzGen-style worst-case rank aggregation (higher is better).

    Each stage ranks candidates by descending logit (rank 1 = best).  The
    aggregated score is ``-max_m rank_m`` so that the worst stage dominates.
    """
    v = np.asarray(stage_logits, dtype=np.float64)
    if v.ndim != 2:
        raise ValueError("stage_logits must be 2D (n, M).")
    ranks = np.column_stack([rankdata(-v[:, m], method="average") for m in range(v.shape[1])])
    return -np.max(ranks, axis=1)
