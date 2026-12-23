"""Discrete Shannon entropy estimators, bias corrections, and confidence intervals.

All entropy values are returned in bits (base-2 logarithms) unless explicitly noted.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import numpy as np

EULER_GAMMA = 0.5772156649015329


def _clean_counts(counts: Iterable[int | float]) -> Tuple[np.ndarray, int]:
    arr = np.asarray(list(counts), dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("counts must be a 1D sequence")
    if np.any(arr < 0):
        raise ValueError("counts cannot contain negative entries")
    nz = arr[arr > 0]
    total = int(nz.sum())
    return nz, total


def exact_shannon_entropy(probs: Iterable[float]) -> float:
    """Compute exact Shannon entropy H(p) = -sum p_i log2(p_i) in bits."""
    p = np.asarray(list(probs), dtype=np.float64)
    if np.any(p < 0):
        raise ValueError("probabilities must be non-negative")
    s = float(p.sum())
    if not math.isclose(s, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"probabilities must sum to 1 (got {s})")
    nz = p[p > 0]
    return float(-np.sum(nz * np.log2(nz)))


def entropy_mle(counts: Iterable[int | float]) -> float:
    """Plug-in maximum likelihood Shannon entropy estimator (bits)."""
    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan")
    p = nz / float(N)
    return float(-np.sum(p * np.log2(p)))


def entropy_miller_madow(counts: Iterable[int | float]) -> float:
    """Miller-Madow (1955) first-order bias-corrected entropy estimator (bits)."""
    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan")
    h_mle = entropy_mle(nz)
    k_obs = len(nz)
    return float(h_mle + (k_obs - 1) / (2.0 * N * math.log(2.0)))


def _grassberger_G(n_max: int) -> np.ndarray:
    """Compute Grassberger (2003) G_n values for n = 0..n_max."""
    G = np.zeros(n_max + 1, dtype=np.float64)
    if n_max >= 1:
        G[1] = -EULER_GAMMA - math.log(2.0)
    for n in range(2, n_max + 1):
        if n % 2 == 0:
            G[n] = G[n - 1] + 2.0 / (n - 1)
        else:
            G[n] = G[n - 1]
    return G


def entropy_grassberger(counts: Iterable[int | float]) -> float:
    """Grassberger (1988, 2003) finite-sample digamma/harmonic entropy estimator (bits)."""
    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan")
    if N == 1:
        return 0.0
    n_max = int(nz.max())
    G = _grassberger_G(n_max)
    h_nats = math.log(N) - float(np.sum(nz * G[nz])) / float(N)
    return float(max(0.0, h_nats / math.log(2.0)))


def entropy_chao_shen(counts: Iterable[int | float]) -> float:
    """Chao & Shen (2003) coverage + Horvitz-Thompson Shannon entropy estimator (bits)."""
    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan")
    if N == 1 or len(nz) == 1:
        return 0.0
    f1 = int(np.sum(nz == 1))
    # Guard against f1 == N (all singletons), following Chao & Shen (2003) convention
    if f1 == N:
        f1 = N - 1
    C_hat = 1.0 - f1 / float(N)
    p_tilde = C_hat * (nz / float(N))
    # Guard numerical edge case 1 - (1 - p_tilde)^N == 0
    denom = -np.expm1(N * np.log1p(-p_tilde))
    denom = np.maximum(denom, 1e-15)
    h = -np.sum((p_tilde * np.log2(p_tilde)) / denom)
    return float(max(0.0, h))


def estimate_all(counts: Iterable[int | float]) -> Dict[str, float]:
    """Compute all four entropy estimators (in bits) on a count vector."""
    nz, N = _clean_counts(counts)
    return {
        "N": float(N),
        "K_obs": float(len(nz)),
        "mle": entropy_mle(nz),
        "miller_madow": entropy_miller_madow(nz),
        "grassberger": entropy_grassberger(nz),
        "chao_shen": entropy_chao_shen(nz),
    }


def bootstrap_entropy_ci(
    counts: Iterable[int | float],
    estimator: str = "grassberger",
    n_boot: int = 400,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float, float]:
    """Nonparametric multinomial bootstrap estimate and (1 - alpha) percentile CI."""
    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan"), float("nan"), float("nan")
    est_fn = {
        "mle": entropy_mle,
        "miller_madow": entropy_miller_madow,
        "grassberger": entropy_grassberger,
        "chao_shen": entropy_chao_shen,
    }[estimator]
    point = est_fn(nz)
    if N == 1 or len(nz) <= 1:
        return point, point, point
    if rng is None:
        rng = np.random.default_rng(42)
    probs = nz / float(N)
    draws = rng.multinomial(N, probs, size=n_boot)
    vals = np.fromiter((est_fn(row) for row in draws), dtype=np.float64, count=n_boot)
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return point, lo, hi


def coverage_adjusted_bootstrap_ci(
    counts: Iterable[int | float],
    estimator: str = "grassberger",
    n_boot: int = 400,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float, float]:
    """Good-Turing + Chao1 unseen-bin completed parametric bootstrap (1 - alpha) CI.

    Addresses small-N under-coverage of naive multinomial bootstrap by estimating
    unseen probability mass p0 = f1 / N and unseen bin count f0 via bias-corrected Chao1.
    """
    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan"), float("nan"), float("nan")
    est_fn = {
        "mle": entropy_mle,
        "miller_madow": entropy_miller_madow,
        "grassberger": entropy_grassberger,
        "chao_shen": entropy_chao_shen,
    }[estimator]
    point = est_fn(nz)
    if N <= 2 or len(nz) <= 1:
        return point, point, point
    if rng is None:
        rng = np.random.default_rng(42)

    f1 = int(np.sum(nz == 1))
    f2 = int(np.sum(nz == 2))
    if f1 == N:
        f1_adj = N - 1
    else:
        f1_adj = f1
    C_hat = max(1.0 / float(N), 1.0 - f1_adj / float(N))
    p0 = 1.0 - C_hat
    f0_hat = int(math.ceil((f1 * max(0, f1 - 1)) / (2.0 * (f2 + 1)))) if f1 > 1 else (1 if f1 == 1 else 0)

    p_obs = C_hat * (nz / float(N))
    if f0_hat > 0 and p0 > 0:
        p_unseen = np.full(f0_hat, p0 / float(f0_hat), dtype=np.float64)
        probs = np.concatenate([p_obs, p_unseen])
    else:
        probs = nz / float(N)
    probs = probs / probs.sum()

    draws = rng.multinomial(N, probs, size=n_boot)
    vals = np.fromiter((est_fn(row) for row in draws), dtype=np.float64, count=n_boot)
    # Center around the point estimate to preserve estimator bias correction while capturing tail variance
    centered_lo = point - float(np.quantile(vals - np.mean(vals), 1.0 - alpha / 2.0))
    centered_hi = point - float(np.quantile(vals - np.mean(vals), alpha / 2.0))
    return point, max(0.0, centered_lo), max(0.0, centered_hi)


def jackknife_entropy_ci(
    counts: Iterable[int | float],
    estimator: str = "grassberger",
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Leave-one-observation-out jackknife estimate and normal-approx (1 - alpha) CI."""
    from scipy.stats import norm

    nz, N = _clean_counts(counts)
    if N == 0:
        return float("nan"), float("nan"), float("nan")
    est_fn = {
        "mle": entropy_mle,
        "miller_madow": entropy_miller_madow,
        "grassberger": entropy_grassberger,
        "chao_shen": entropy_chao_shen,
    }[estimator]
    point = est_fn(nz)
    if N <= 2 or len(nz) <= 1:
        return point, point, point

    # Each distinct bin count c_i occurs in c_i identical leave-one-out vectors
    loo_vals = []
    weights = []
    for i in range(len(nz)):
        mod = nz.copy()
        mod[i] -= 1
        loo_vals.append(est_fn(mod))
        weights.append(int(nz[i]))
    loo_arr = np.asarray(loo_vals, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    loo_mean = float(np.sum(w_arr * loo_arr) / float(N))
    var_jack = ((N - 1.0) / float(N)) * float(np.sum(w_arr * (loo_arr - loo_mean) ** 2))
    se_jack = math.sqrt(max(0.0, var_jack))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    return point, max(0.0, point - z * se_jack), point + z * se_jack
