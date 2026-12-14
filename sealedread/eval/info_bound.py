"""Property 1 (Appendix A): the conditional bottleneck.

Every reasoning-phase token depends on C only through (i) the pasted text (including labels and
their order in C) and (ii) the choice of the ID set. Choosing 1–K IDs out of N chunks carries at
most  B(N, K) = log2 Σ_{j=1..K} C(N, j)  bits per round, so over R_max rounds the record receives
at most R_max · B(N, K) bits about C beyond the declared pasted text (given Z = (A, Q, N)).
Dropping the conditioning on N adds at most H(N | A, Q) ≤ log2 9999 ≈ 13.3 bits.
"""
from __future__ import annotations

import math


def bits_per_round(N: int, K: int = 3) -> float:
    return math.log2(sum(math.comb(N, j) for j in range(1, min(K, N) + 1)))


def total_bits(N: int, K: int = 3, R_max: int = 8) -> float:
    return R_max * bits_per_round(N, K)


def bound_table(K: int = 3, R_max: int = 8) -> list[dict]:
    """Reproduces the appendix table (N from mean chunk length 256 / 128 tokens at 32K–128K)."""
    rows = []
    for mean_len, Ns in ((256, (128, 256, 512)), (128, (256, 512, 1024))):
        for L, N in zip(("32K", "64K", "128K"), Ns):
            b = bits_per_round(N, K)
            rows.append({"mean_chunk_tokens": mean_len, "length": L, "N": N, "bits_per_round": round(b, 1),
                         "total_bits": round(R_max * b)})
    return rows


N_CONDITIONING_BITS = math.log2(9999)
