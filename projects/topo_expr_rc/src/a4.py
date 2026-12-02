"""A4-block exploratory ablation helpers: stage-wise feature blocks and cluster normalisation.

A4-block is the post-hoc follow-up proposed in ``docs/10`` §7 item 2: give every
wet-lab stage its own feature subset instead of forcing one shared block on all
stages, and normalise scores *inside* each cluster before a global selection.
It is **exploratory**: the design was frozen before execution (``docs/13``) but
motivated by the Gate 1a failure, so it is not a pre-registered confirmatory
experiment and cannot change the Gate 1 decision on its own (Gate 1b fails
independently).  The name ``A4`` is local to Cascade-CRC; it is unrelated to the
WellSafe-Cell A4 row (``A3 + unweighted LTT``).

Two pieces live here:

* ``BlockStagedCascade`` — the same staged-censored likelihood as
  ``cascade_model.StagedCascade`` but with a per-stage design matrix, so a
  feature outside stage ``m``'s block has *exactly* zero coefficient in stage
  ``m``.  Blocks are frozen from domain priors before execution, but they are
  **not pre-registered**: the design is post-hoc to the Gate 1a failure.
* ``within_group_percentile`` / ``within_group_robust_z`` — label-free
  within-cluster score normalisation.  A new cluster at screening time has
  unlabeled candidates, so its percentile map is computable without labels.

Nothing in this module uses the evaluation labels of the rows it scores; the
callers fit everything on held-out groups (see ``scripts/run_a4.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from .operators import serial_log_cascade_score, staged_conditional_survival_loglik

# ---------------------------------------------------------------------------
# Frozen (not pre-registered) stage -> feature blocks
# ---------------------------------------------------------------------------
# Names are the columns of ``cascade_model.FEATURE_SPECS_*``; the sign prior
# stays in the parent spec, this module only selects which columns each stage
# may use.  The rationale is written next to each block so that a reviewer can
# see the hypothesis *before* the numbers.

# Garcia (2026), stages Expressed -> Soluble -> Monomeric -> CD.
# Each stage is assigned a *distinct* evidence source so that stage 1 and 2 do
# not share an identical block (which would make "per-stage subsets" vacuous):
#   stage 1 expression: ESMFold monomer folding confidence
#   stage 2 solubility: MPNN sequence-structure / solubility-style score
#   stage 3 monomeric : AF2 monomer confidence + interface PAE
#   stage 4 CD        : AF3 confidence (newest model, binding/conformation readout)
STAGE_FEATURE_BLOCKS_GARCIA: tuple[tuple[str, ...], ...] = (
    ("ESMFold pLDDT",),
    ("MPNN Score",),
    ("AlphaFold2 pLDDT 25 recycles", "AlphaFold2 PAE"),
    ("AlphaFold3 pLDDT",),
)

# Bits to Binders (2026), stages recovery -> CAR-T enrichment.
#   stage 1 recovery : Boltz binder pLDDT + soluble MPNN
#   stage 2 enrichment: Boltz binding confidence trio + ESM-2 binder likelihood
STAGE_FEATURE_BLOCKS_B2B: tuple[tuple[str, ...], ...] = (
    ("boltz_plddt_binder_none", "boltz_autoregwithseq_solublempnn"),
    (
        "boltz_A_B_lis_score",
        "boltz_A_B_pdockq",
        "boltz_A_B_ipSAE",
        "esm2_binder_LL_car_target",
    ),
)

# Overath has a binary binder label and one stage, so a feature block is
# vacuous; the row is kept for the normalisation-only sensitivity.
STAGE_FEATURE_BLOCKS_OVERATH: tuple[tuple[str, ...], ...] = (
    ("af2_plddt_binder", "af2_pae_interaction", "boltz1_iptm_avg"),
)


def resolve_stage_blocks(
    feature_names: Sequence[str],
    stage_blocks: Sequence[Sequence[str]],
) -> tuple[tuple[int, ...], ...]:
    """Map the frozen stage blocks to column indices of the feature matrix.

    Raises if a block names a column that is not in ``feature_names``, if a
    stage block is empty, or if two stages share an identical block set (which
    would make "per-stage independent subsets" vacuous); silent fallback would
    make the ablation ambiguous.
    """
    index = {name: i for i, name in enumerate(feature_names)}
    missing = sorted({name for block in stage_blocks for name in block if name not in index})
    if missing:
        raise ValueError(f"Stage blocks name unknown features: {missing}")
    resolved = tuple(tuple(int(index[name]) for name in block) for block in stage_blocks)
    if any(len(block) == 0 for block in resolved):
        raise ValueError("Every stage block must contain at least one feature.")
    seen: set[frozenset[int]] = set()
    for block in resolved:
        key = frozenset(block)
        if key in seen:
            raise ValueError("Two stages share an identical feature block; stage subsets are not independent.")
        seen.add(key)
    return resolved


@dataclass(frozen=True)
class BlockStagedCascade:
    """Per-stage logistic cascade with a stage-specific feature block.

    ``v_m(x) = b_m0 + sum_{j in B_m} b_mj x_j`` and the score is the Theorem 2A
    aggregation ``S = sum_m log sigma(v_m)``.  Features outside ``B_m`` have a
    structural zero coefficient in stage ``m`` (they are absent from the design
    matrix, not shrunk to a small value).
    """

    block_betas: tuple[np.ndarray, ...]
    blocks: tuple[tuple[int, ...], ...]
    n_features: int
    feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.blocks) != len(self.block_betas):
            raise ValueError("blocks and block_betas must have the same length.")
        for cols, beta in zip(self.blocks, self.block_betas):
            if beta.shape != (len(cols) + 1,):
                raise ValueError("Each block beta must have length len(block) + 1.")

    @property
    def n_stages(self) -> int:
        return len(self.blocks)

    def stage_logits(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("X must have shape (n, n_features) matching the fitted model.")
        out = np.empty((len(X), self.n_stages), dtype=np.float64)
        for m, (cols, beta) in enumerate(zip(self.blocks, self.block_betas)):
            out[:, m] = beta[0] + X[:, list(cols)] @ beta[1:]
        return out

    def score(self, X: np.ndarray) -> np.ndarray:
        """Theorem 2A score ``S_cas = sum_m log sigma(v_m)`` (higher is better)."""
        return serial_log_cascade_score(self.stage_logits(X))

    def zero_padded_betas(self) -> np.ndarray:
        """``(n_stages, n_features + 1)`` coefficients with structural zeros.

        Useful for reporting and for checking that out-of-block coefficients
        are exactly zero.
        """
        out = np.zeros((self.n_stages, self.n_features + 1), dtype=np.float64)
        for m, (cols, beta) in enumerate(zip(self.blocks, self.block_betas)):
            out[m, 0] = beta[0]
            out[m, np.asarray(cols, dtype=np.int64) + 1] = beta[1:]
        return out


def fit_staged_cascade_blocks(
    X: np.ndarray,
    outcome_stage: np.ndarray,
    blocks: Sequence[Sequence[int]],
    l2: float = 1e-3,
    max_iter: int = 3000,
) -> BlockStagedCascade:
    """Fit a per-stage-block cascade by the exact staged-censored likelihood.

    ``outcome_stage`` uses the encoding of
    :func:`operators.staged_conditional_survival_loglik`: ``k`` in ``1..M`` is
    the first failed stage and ``M + 1`` is full survival; rows with ``k = -1``
    are excluded from fitting but can still be scored.
    """
    X = np.asarray(X, dtype=np.float64)
    k = np.asarray(outcome_stage)
    if X.ndim != 2:
        raise ValueError("X must be 2D.")
    if k.shape != (len(X),):
        raise ValueError("outcome_stage must have length n.")
    blocks = tuple(tuple(int(j) for j in block) for block in blocks)
    if not blocks:
        raise ValueError("At least one stage block is required.")
    n_features = X.shape[1]
    for block in blocks:
        if not block:
            raise ValueError("Every stage block must contain at least one feature.")
        if min(block) < 0 or max(block) >= n_features:
            raise ValueError("Stage block column index out of range.")

    keep = (k >= 1) & (k <= len(blocks) + 1)
    if not keep.any():
        raise ValueError("No usable staged outcomes to fit.")
    Xk = X[keep]
    kk = k[keep].astype(np.int64)

    sizes = [len(block) + 1 for block in blocks]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(theta[offsets[i] : offsets[i + 1]] for i in range(len(blocks)))

    def conditional_probs(theta: np.ndarray) -> np.ndarray:
        betas = unpack(theta)
        eta = np.column_stack(
            [beta[0] + Xk[:, list(cols)] @ beta[1:] for cols, beta in zip(blocks, betas)]
        )
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))

    def nll(theta: np.ndarray) -> float:
        p = conditional_probs(theta)
        ll = staged_conditional_survival_loglik(p, kk)
        betas = unpack(theta)
        penalty = l2 * sum(float(np.sum(beta[1:] ** 2)) for beta in betas)
        return float(-np.mean(ll) + penalty)

    theta0 = np.zeros(int(offsets[-1]), dtype=np.float64)
    theta0[offsets[:-1]] = -0.5
    res = minimize(
        nll,
        theta0,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not np.isfinite(res.fun) or int(res.status) == 2:
        # status 2 is L-BFGS-B "abnormal termination" (line-search failure);
        # a finite objective there is not a trustworthy optimum.
        raise RuntimeError(f"Block staged cascade fit failed: {res.message}")
    betas = unpack(res.x)
    return BlockStagedCascade(
        block_betas=tuple(np.asarray(b, dtype=np.float64) for b in betas),
        blocks=blocks,
        n_features=int(n_features),
    )


# ---------------------------------------------------------------------------
# Label-free within-cluster normalisation
# ---------------------------------------------------------------------------


def within_group_percentile(scores: np.ndarray, groups: Sequence) -> np.ndarray:
    """Mid-rank percentile of every row inside its own cluster.

    ``u_i = (r_i - 0.5) / n_g`` where ``r_i`` is the 1-based average rank of
    the score inside group ``g``.  Values lie in ``(0, 1)``; ties get the same
    value; a singleton group gets ``0.5``.  No labels are used, so the map is
    computable for a newly arrived, unlabeled cluster.
    """
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.ndim != 1 or s.shape != g.shape:
        raise ValueError("scores and groups must be identical 1D arrays.")
    if np.any(~np.isfinite(s)):
        raise ValueError("scores must be finite; drop unscored rows before normalising.")
    out = np.empty(len(s), dtype=np.float64)
    for name in np.unique(g):
        m = g == name
        n = int(m.sum())
        ranks = rankdata(s[m], method="average")
        out[m] = (ranks - 0.5) / n
    return out


def within_group_robust_z(scores: np.ndarray, groups: Sequence) -> np.ndarray:
    """Robust within-cluster z-score ``(s - median) / IQR`` (label-free).

    Falls back to the standard deviation when the IQR is zero and to a unit
    scale when the cluster is constant.  This is a sensitivity alternative to
    the percentile map: it keeps some within-cluster magnitude information.
    """
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.ndim != 1 or s.shape != g.shape:
        raise ValueError("scores and groups must be identical 1D arrays.")
    if np.any(~np.isfinite(s)):
        raise ValueError("scores must be finite; drop unscored rows before normalising.")
    out = np.empty(len(s), dtype=np.float64)
    for name in np.unique(g):
        m = g == name
        ss = s[m]
        med = float(np.median(ss))
        q75, q25 = np.percentile(ss, [75.0, 25.0])
        scale = float(q75 - q25)
        if scale <= 0.0:
            scale = float(np.std(ss))
        if scale <= 0.0:
            scale = 1.0
        out[m] = (ss - med) / scale
    return out


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def top_k_tie_diagnostics(scores: np.ndarray, k: int) -> dict[str, object]:
    """Describe ties at the global top-``k`` boundary.

    A large ``n_equal`` at the cutoff means the top-``k`` mask is tie-broken by
    row order, not by the score; report it instead of hiding it.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError("scores must be 1D.")
    k = int(max(0, min(k, len(s))))
    if k == 0:
        return {"k": 0, "cutoff": None, "n_above": 0, "n_equal": 0, "n_tied_from_cutoff": 0}
    order = np.argsort(-s, kind="stable")
    cutoff = float(s[order[k - 1]])
    n_above = int((s > cutoff).sum())
    n_equal = int((s == cutoff).sum())
    return {
        "k": k,
        "cutoff": cutoff,
        "n_above": n_above,
        "n_equal": n_equal,
        "n_tied_from_cutoff": int(k - n_above),
    }


def selected_fraction_by_group(mask: np.ndarray, groups: Sequence) -> dict[str, dict[str, float]]:
    """Per-cluster selected fraction plus its min/max/mean across clusters."""
    m = np.asarray(mask, dtype=bool)
    g = np.asarray(groups)
    if m.shape != g.shape:
        raise ValueError("mask and groups must have identical shape.")
    per: dict[str, dict[str, float]] = {}
    fractions = []
    for name in np.unique(g):
        idx = g == name
        n = int(idx.sum())
        n_sel = int(m[idx].sum())
        frac = float(n_sel / n) if n else 0.0
        per[str(name)] = {"n": n, "n_selected": n_sel, "fraction": frac}
        fractions.append(frac)
    arr = np.asarray(fractions, dtype=np.float64) if fractions else np.zeros(1)
    return {
        "per_group": per,
        "fraction_min": float(arr.min()),
        "fraction_max": float(arr.max()),
        "fraction_mean": float(arr.mean()),
    }
