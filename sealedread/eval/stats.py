"""Statistics (Mục 6.8).

Paired comparison: SE(Δ) ≈ sqrt(d / n), with d the share of discordant questions.
With d = 0.2: n = 1,000 → MDE (power 80%, α = 5%) = 4.0 points; power to detect a true 3-point
difference = 0.56. n = 1,500 → MDE 3.2; n = 2,000 → MDE 2.8 (power 0.85 for 3 points).

Cluster bootstrap: one cluster = one original question with all its length/noise variants.
With 3 seeds, each question's score is averaged over seeds *before* the cluster bootstrap;
per-seed Δ is reported next to the CI. Holm correction for the RQ2 sub-criteria.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import norm


def paired_se(d: float, n: int) -> float:
    return math.sqrt(d / n)


def mde(d: float, n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable effect (in points, 0–100) of a paired comparison."""
    return 100 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * paired_se(d, n)


def power_for(effect_points: float, d: float, n: int, alpha: float = 0.05) -> float:
    se = 100 * paired_se(d, n)
    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf(effect_points / se - z) + norm.cdf(-effect_points / se - z))


def discordance(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean((a >= 0.5) != (b >= 0.5)))


def sample_size_rule(d: float, options: Sequence[int] = (1000, 1500, 2000), target: float = 3.5,
                     alpha: float = 0.05, power: float = 0.80) -> int:
    """Pre-registered rule at 128K: smallest n with MDE ≤ 3.5; else 2,000."""
    for n in options:
        if mde(d, n, alpha, power) <= target:
            return n
    return options[-1]


@dataclass
class DeltaCI:
    delta: float           # in points
    lo: float
    hi: float
    n_clusters: int
    per_seed: list[float] | None = None

    def __str__(self) -> str:
        s = f"Δ = {self.delta:+.2f} [{self.lo:+.2f}, {self.hi:+.2f}] (n_clusters={self.n_clusters})"
        if self.per_seed:
            s += " per-seed: " + ", ".join(f"{x:+.2f}" for x in self.per_seed)
        return s


def _per_question(scores: Mapping[str, Sequence[float]] | Mapping[str, float]) -> dict[str, float]:
    out = {}
    for q, v in scores.items():
        out[q] = float(np.mean(v)) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
    return out


def cluster_bootstrap_delta(a: Mapping[str, float | Sequence[float]], b: Mapping[str, float | Sequence[float]],
                            cluster_of: Mapping[str, str], n_boot: int = 10_000, alpha: float = 0.05,
                            seed: int = 0, per_seed: list[float] | None = None) -> DeltaCI:
    """Paired Δ = mean(a) − mean(b) (points) with a cluster bootstrap CI.

    ``a``/``b`` map question-variant id → score (0/1) or list of per-seed scores (averaged first).
    """
    a_, b_ = _per_question(a), _per_question(b)
    keys = sorted(set(a_) & set(b_))
    if not keys:
        raise ValueError("no paired questions")
    clusters: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        clusters[cluster_of.get(k, k)].append(k)
    cl_names = sorted(clusters)
    diffs_sum = np.array([sum(a_[k] - b_[k] for k in clusters[c]) for c in cl_names])
    counts = np.array([len(clusters[c]) for c in cl_names])
    delta = 100 * diffs_sum.sum() / counts.sum()
    rng = np.random.default_rng(seed)
    m = len(cl_names)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot = 100 * diffs_sum[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return DeltaCI(float(delta), float(lo), float(hi), m, per_seed)


def cluster_bootstrap_mean(a: Mapping[str, float | Sequence[float]], cluster_of: Mapping[str, str],
                           n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> DeltaCI:
    zero = {k: 0.0 for k in a}
    return cluster_bootstrap_delta(a, zero, cluster_of, n_boot, alpha, seed)


def diff_of_diffs(a1, b1, a2, b2, cluster_of, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> DeltaCI:
    """(a1 − b1) − (a2 − b2) with a cluster bootstrap (e.g. ΔNM(128K) − ΔNM(8K), shared questions)."""
    d1 = {k: _per_question(a1)[k] - _per_question(b1)[k] for k in set(_per_question(a1)) & set(_per_question(b1))}
    d2 = {k: _per_question(a2)[k] - _per_question(b2)[k] for k in set(_per_question(a2)) & set(_per_question(b2))}
    # pair by cluster (the same original question at two settings)
    by_c1: dict[str, list[float]] = defaultdict(list)
    by_c2: dict[str, list[float]] = defaultdict(list)
    for k, v in d1.items():
        by_c1[cluster_of.get(k, k)].append(v)
    for k, v in d2.items():
        by_c2[cluster_of.get(k, k)].append(v)
    cl = sorted(set(by_c1) & set(by_c2))
    vals = np.array([np.mean(by_c1[c]) - np.mean(by_c2[c]) for c in cl])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), size=(n_boot, len(cl)))
    boot = 100 * vals[idx].mean(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return DeltaCI(float(100 * vals.mean()), float(lo), float(hi), len(cl))


def holm(pvalues: Mapping[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm–Bonferroni: which hypotheses are rejected at family-wise level alpha."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    still = True
    for i, (k, p) in enumerate(items):
        if still and p <= alpha / (m - i):
            out[k] = True
        else:
            still = False
            out[k] = False
    return out


def bootstrap_pvalue(a, b, cluster_of, n_boot: int = 10_000, seed: int = 0) -> float:
    """One-sided p-value for Δ > 0 from the cluster bootstrap distribution (null shifted)."""
    a_, b_ = _per_question(a), _per_question(b)
    keys = sorted(set(a_) & set(b_))
    clusters: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        clusters[cluster_of.get(k, k)].append(k)
    cl = sorted(clusters)
    s = np.array([sum(a_[k] - b_[k] for k in clusters[c]) for c in cl])
    n = np.array([len(clusters[c]) for c in cl])
    obs = s.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), size=(n_boot, len(cl)))
    boot = s[idx].sum(1) / n[idx].sum(1) - obs
    return float((np.sum(boot >= obs) + 1) / (n_boot + 1))


def mde_table(d: float = 0.2) -> list[dict]:
    rows = []
    for n in (1000, 1500, 2000):
        rows.append({"n": n, "d": d, "MDE": round(mde(d, n), 2), "power@3": round(power_for(3.0, d, n), 2)})
    return rows
