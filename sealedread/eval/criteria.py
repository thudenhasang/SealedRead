"""Pre-registered success criteria, gates and decision rules (Mục 6.7, Mục 7).

ΔX = EM(SealedRead) − EM(X) on the internal test set, hard noise, final checkpoint; the main
point is 128K. Three main criteria (one per RQ) are *not* multiplicity-corrected against each
other; all three are always reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .stats import DeltaCI, holm


@dataclass
class Verdict:
    name: str
    passed: bool
    detail: str
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.name}: {self.detail}" + \
            ("".join(f"\n    - {n}" for n in self.notes))


# ----------------------------------------------------------------------------- seed rule
def needs_more_seeds(d_b1: DeltaCI, d_nm: DeltaCI, d_b3: DeltaCI, margin: float = 3.0) -> bool:
    """Run seed 1 first. If at 128K ΔB1, ΔNM or ΔB3 is within 3 points of its threshold (CI lower bound
    within 3 points of 0, or the ΔB1 point estimate within 3 points of +2), train and test 2 more
    seeds and score the 3-seed mean; otherwise conclude on seed 1."""
    near = any(abs(d.lo) <= margin for d in (d_b1, d_nm, d_b3))
    near = near or abs(d_b1.delta - 2.0) <= margin
    return near


# ----------------------------------------------------------------------------- RQ verdicts
def rq1(d_b1: DeltaCI, d_b0: DeltaCI, minimal: bool = False) -> Verdict:
    ok = d_b1.delta >= 2.0 and d_b1.lo > 0 and d_b0.lo > 0
    v = Verdict("RQ1", ok, f"ΔB1 {d_b1}; ΔB0 {d_b0} (need ΔB1 ≥ +2 with CI lo > 0, and ΔB0 CI lo > 0)")
    if minimal:
        v.notes.append("minimal version (stopped at SFT, one seed): CI does not reflect training variance")
    return v


def rq2(d_nm: DeltaCI, sub_pvalues: dict[str, float] | None = None, sub_cis: dict[str, DeltaCI] | None = None,
        alpha: float = 0.05) -> Verdict:
    """Main: CI lower bound of ΔNM > 0. Secondary (Holm over three): (a) same pasted chunks:
    EM(SR-oracle) − EM(NM-oracle) at 128K; (b) ΔNM(128K) − ΔNM(8K); (c) ΔNM(hard) − ΔNM(easy) at 32K."""
    ok = d_nm.lo > 0
    v = Verdict("RQ2", ok, f"ΔNM {d_nm} (need CI lo > 0)")
    if sub_pvalues:
        rej = holm(sub_pvalues, alpha)
        for k in sorted(sub_pvalues):
            ci = sub_cis.get(k) if sub_cis else None
            v.notes.append(f"sub-criterion {k}: p={sub_pvalues[k]:.4f} Holm-pass={rej[k]}" + (f" {ci}" if ci else ""))
    return v


def rq3(d_b3: DeltaCI) -> Verdict:
    return Verdict("RQ3", d_b3.lo > 0, f"ΔB3 {d_b3} (B3 = dense retriever + reranker; need CI lo > 0)")


def fallback_statements(v1: Verdict, d_nm: DeltaCI, d_b0: DeltaCI, d_b1: DeltaCI, v3: Verdict,
                        hop_jump_excess: float | None = None) -> list[str]:
    """What the paper may claim when criteria fail ("Khi không đạt")."""
    out = []
    if v1.passed and abs(d_nm.delta) < 2:
        out.append("RQ1 passes but |ΔNM(128K)| < 2: the claim is the explicit locate structure; sealing is "
                   "presented as not reducing accuracy and as bounding the information flow.")
    if d_b0.lo > 0 and abs(d_b1.delta) < 2:
        out.append("Beats B0 but ties B1: the gain comes from data and traces, not from the protocol.")
    if d_nm.delta <= -2:
        out.append("ΔNM(128K) ≤ −2: report the negative result, analyse via <locate> recall, the oracle rows "
                   "and the mask/position decomposition.")
    if not v3.passed:
        out.append("RQ3 fails (tie or loss vs B3): the 'read everything to locate' claim does not hold. Present the "
                   "value of the trained sealed reasoning stream and change the title.")
    if hop_jump_excess is not None and hop_jump_excess >= 25:
        out.append("Hop-jump excess over baseline ≥ 25 points: only claim the effect of sealing on the synthesis "
                   "and answering step.")
    return out


# ----------------------------------------------------------------------------- decision point after S3
def s3_decision(d_b1_dev128: DeltaCI, d_b0_dev128: DeltaCI) -> Verdict:
    """Stop at SFT if ΔB1 ≤ −2 at dev 128K with CI upper bound < 0, or if the ΔB0 point estimate ≤ 0."""
    stop = (d_b1_dev128.delta <= -2 and d_b1_dev128.hi < 0) or d_b0_dev128.delta <= 0
    return Verdict("S3 decision", not stop,
                   ("continue to ReST-EM" if not stop else "STOP at SFT (minimal version)") +
                   f"; ΔB1(dev128K) {d_b1_dev128}; ΔB0(dev128K) {d_b0_dev128}")


# ----------------------------------------------------------------------------- S0 gates
def gate_g1(b_minus_d: DeltaCI, pi: DeltaCI) -> list[Verdict]:
    """G1 (zero-shot, 500 dev questions at 128K, oracle pasting): (b) sealed compact frame,
    (b′) sealed full frame, (d) no mask. If the CI95 upper bound of (b)−(d) < 0, RQ2 is reported
    descriptively. Π = (b) − (b′); if its CI95 upper bound < 0, the full frame becomes the main design."""
    return [
        Verdict("G1 sealing headroom", b_minus_d.hi >= 0,
                f"(b)−(d) {b_minus_d}" + (" → RQ2 reported descriptively" if b_minus_d.hi < 0 else "")),
        Verdict("G1 frame (Π)", pi.hi >= 0,
                f"Π=(b)−(b′) {pi}" + (" → full frame becomes the main design" if pi.hi < 0 else "")),
    ]


def gate_g2(recall_full: float, recall_greedy: float) -> Verdict:
    """Fix the ID decoding with the higher zero-shot Recall@3 on dev (no stop)."""
    choice = "full" if recall_full >= recall_greedy else "greedy"
    return Verdict("G2 ID decoding", True, f"Recall@3 full={recall_full:.3f} greedy={recall_greedy:.3f} → {choice}")


def gate_q1(oracle_acc_by_length: dict[str, float], threshold: float = 88.0, parser_ref: float = 85.0) -> Verdict:
    m = sum(oracle_acc_by_length.values()) / max(1, len(oracle_acc_by_length))
    ok = m >= threshold
    return Verdict("Q1 oracle ceiling (Qwen3.5-4B)", ok,
                   f"mean over lengths {m:.1f} (PARSER {parser_ref}) → " +
                   ("comparison with PARSER is a branch objective" if ok else
                    "drop that objective; run the branch only if budget remains after S4 (SR-3.5 vs B0-3.5)"))


def gate_q3(b0_35_mean: float, reference: float = 77.7, tol: float = 3.0) -> Verdict:
    ok = abs(b0_35_mean - reference) <= tol
    return Verdict("Q3 calibration B0-3.5", ok,
                   f"{b0_35_mean:.1f} vs {reference}±{tol} → " +
                   ("numbers may sit next to PARSER" if ok else "run the branch but compare only Δ_base, note the gap"))


def harness_calibration(own_scores: dict[str, float], reported: dict[str, float], tol: float = 3.0) -> Verdict:
    """Re-run the cited paper's base model in our harness (same mode, file, metric). If the mean gap
    over length points / tasks ≤ 3 points, cited numbers may be placed next to ours."""
    keys = sorted(set(own_scores) & set(reported))
    gap = sum(own_scores[k] - reported[k] for k in keys) / max(1, len(keys))
    ok = abs(gap) <= tol
    return Verdict("harness calibration", ok,
                   f"mean gap {gap:+.2f} over {len(keys)} points (tol {tol})" +
                   ("" if ok else " → find the cause (prompt, truncated context/output, grader), fix and re-run; "
                                  "otherwise compare only Δ_base on the same backbone"))


CALIBRATION_ANCHORS = {
    # LongBench multi-hop, Qwen3-4B-Instruct-2507, LongPAS grading (GPT-OSS-120B judge, mean of 4 samples)
    "longbench": {"2wiki": 63.3, "hotpotqa": 67.6, "musique": 28.8},
    # FRAMES, Qwen3-4B-Instruct-2507, same grading
    "frames": {"all": 46.8},
    # HotpotQA (MemAgent file), Qwen3.5-4B thinking on, T = 0 (PARSER setting): mean 7K–112K
    "hotpotqa_memagent_qwen35": {"mean": 77.7},
}
