"""Result tables and the criteria report (markdown)."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from ..config import EvalConfig
from . import criteria as C
from .metrics import bm25_rank_stratum, mean
from .stats import DeltaCI, bootstrap_pvalue, cluster_bootstrap_delta, diff_of_diffs, discordance, mde, \
    sample_size_rule


def by_system(records: Iterable[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        out[r["system"]].append(r)
    return out


def per_question(records: Sequence[dict], metric: str = "em", length: int | None = None,
                 noise: str | None = None) -> dict[str, list[float]]:
    """qid → list of scores (over seeds/samples) for one system, filtered by length/noise."""
    out: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if length is not None and r["length"] != length:
            continue
        if noise is not None and r["noise"] != noise:
            continue
        v = r.get(metric)
        if v is not None:
            out[r["qid"]].append(float(v))
    return out


def clusters(records: Iterable[dict]) -> dict[str, str]:
    return {r["qid"]: r["cluster"] for r in records}


def _fmt(x: float | None, nd: int = 1) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def accuracy_table(recs: dict[str, list[dict]], metric: str = "em", noise: str = "hard",
                   lengths: Sequence[int] = (8000, 32000, 64000, 128000)) -> str:
    head = "| system | " + " | ".join(f"{L // 1000}K" for L in lengths) + " |"
    lines = [head, "|" + "---|" * (len(lengths) + 1)]
    for sysname, rs in recs.items():
        cells = []
        for L in lengths:
            pq = per_question(rs, metric, L, noise)
            cells.append(_fmt(100 * float(np.mean([np.mean(v) for v in pq.values()])) if pq else None))
        lines.append(f"| {sysname} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def locate_table(recs: dict[str, list[dict]], length: int | None = None, noise: str | None = "hard") -> str:
    lines = ["| system | P | R | F2 | Recall@3 | #IDs | rounds | R_max hit | valid | noise-stuck | hop-jump | "
             "hop-jump excess | UCR |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sysname, rs in recs.items():
        rs = [r for r in rs if (length is None or r["length"] == length) and (noise is None or r["noise"] == noise)]
        if not rs:
            continue

        def m(k, scale=100.0):
            v = mean([None if r.get(k) is None else float(r[k]) for r in rs])
            return None if v is None else scale * v

        lines.append("| " + " | ".join([sysname, _fmt(m("loc_P")), _fmt(m("loc_R")), _fmt(m("loc_F2")), _fmt(m("recall3")),
                                         _fmt(m("n_ids", 1), 2), _fmt(m("rounds", 1), 2), _fmt(m("hit_rmax")),
                                         _fmt(m("valid")), _fmt(m("noise_stuck")), _fmt(m("hop_jump")),
                                         _fmt(_excess(rs)), _fmt(m("ucr"))]) + " |")
    return "\n".join(lines)


def _excess(rs: list[dict]) -> float | None:
    """Hop-jump rate minus the BM25 baseline rate (points), over questions where both are defined."""
    pairs = [(r["hop_jump"], r["hop_jump_base"]) for r in rs
             if r.get("hop_jump") is not None and r.get("hop_jump_base") is not None]
    if not pairs:
        return None
    return 100 * (sum(float(a) for a, _ in pairs) - sum(float(b) for _, b in pairs)) / len(pairs)


def stratified_table(recs: dict[str, list[dict]], metric: str = "em") -> str:
    strata = ("top3", "middle", "outside24")
    lines = ["| system | " + " | ".join(strata) + " |", "|---|---|---|---|"]
    for sysname, rs in recs.items():
        cells = []
        for s in strata:
            v = [r[metric] for r in rs if bm25_rank_stratum(r.get("hardest_gold_bm25_rank")) == s]
            cells.append(_fmt(100 * float(np.mean(v)) if v else None))
        lines.append(f"| {sysname} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def delta(recs: dict[str, list[dict]], a: str, b: str, length: int, noise: str = "hard", metric: str = "em",
          n_boot: int = 10_000, seed: int = 0) -> DeltaCI:
    ra, rb = recs[a], recs[b]
    cl = clusters(ra + rb)
    per_seed = None
    seeds = sorted({r.get("seed", 1) for r in ra} & {r.get("seed", 1) for r in rb})
    if len(seeds) > 1:
        per_seed = []
        for s in seeds:
            pa = per_question([r for r in ra if r.get("seed", 1) == s], metric, length, noise)
            pb = per_question([r for r in rb if r.get("seed", 1) == s], metric, length, noise)
            k = set(pa) & set(pb)
            per_seed.append(100 * float(np.mean([np.mean(pa[q]) - np.mean(pb[q]) for q in k])) if k else float("nan"))
    return cluster_bootstrap_delta(per_question(ra, metric, length, noise), per_question(rb, metric, length, noise),
                                   cl, n_boot=n_boot, seed=seed, per_seed=per_seed)


def _has(recs: dict[str, list[dict]], name: str, length: int | None = None, noise: str | None = "hard",
         metric: str = "em") -> bool:
    return name in recs and bool(per_question(recs[name], metric, length, noise))


def criteria_report(recs: dict[str, list[dict]], cfg: EvalConfig | None = None, main_length: int = 128_000,
                    metric: str = "em", minimal: bool = False, short_length: int = 8_000,
                    mid_length: int = 32_000) -> str:
    """RQ1–RQ3 verdicts. Each criterion is computed as soon as its systems are present (missing ones
    are listed), so a partial run (e.g. before B3 exists) still reports RQ1 and RQ2."""
    cfg = cfg or EvalConfig()
    out = ["## Pre-registered criteria (internal test, hard noise, final checkpoint)"]
    if not _has(recs, "SR", main_length, metric=metric):
        out.append(f"SR has no records at {main_length // 1000}K (hard) — nothing to compare")
        return "\n".join(out)
    others = ("B0", "B1", "NM", "B3")
    missing = [x for x in others if not _has(recs, x, main_length, metric=metric)]
    if missing:
        out.append(f"- missing systems at {main_length // 1000}K: {missing} (criteria that need them are skipped)")
    d = {x: delta(recs, "SR", x, main_length, "hard", metric, cfg.bootstrap_samples)
         for x in others if x not in missing}
    for x, v in d.items():
        out.append(f"- Δ{x} @ {main_length // 1000}K: {v}")
    v1 = v3 = None
    if "B1" in d and "B0" in d:
        v1 = C.rq1(d["B1"], d["B0"], minimal=minimal)
        out.append(str(v1))
    if "NM" in d:
        subs_p, subs_ci = {}, {}
        cl = clusters(sum(recs.values(), []))
        if _has(recs, "SR-oracle", main_length, metric=metric) and _has(recs, "NM-oracle", main_length, metric=metric):
            a = per_question(recs["SR-oracle"], metric, main_length, "hard")
            b = per_question(recs["NM-oracle"], metric, main_length, "hard")
            subs_ci["a"] = cluster_bootstrap_delta(a, b, cl)
            subs_p["a"] = bootstrap_pvalue(a, b, cl)
        sr8, nm8 = per_question(recs["SR"], metric, short_length, "hard"), per_question(recs["NM"], metric, short_length, "hard")
        sr128, nm128 = per_question(recs["SR"], metric, main_length, "hard"), per_question(recs["NM"], metric, main_length, "hard")
        if sr8 and nm8 and short_length != main_length:
            subs_ci["b"] = diff_of_diffs(sr128, nm128, sr8, nm8, cl)
            subs_p["b"] = _p_from_ci(subs_ci["b"])
        srh, nmh = per_question(recs["SR"], metric, mid_length, "hard"), per_question(recs["NM"], metric, mid_length, "hard")
        sre, nme = per_question(recs["SR"], metric, mid_length, "easy"), per_question(recs["NM"], metric, mid_length, "easy")
        if sre and nme and srh and nmh:
            subs_ci["c"] = diff_of_diffs(srh, nmh, sre, nme, cl)
            subs_p["c"] = _p_from_ci(subs_ci["c"])
        out.append(str(C.rq2(d["NM"], subs_p, subs_ci)))
    if "B3" in d:
        v3 = C.rq3(d["B3"])
        out.append(str(v3))
    if all(x in d for x in ("B1", "NM", "B3")):
        out.append(f"- seed rule → run 2 more seeds: {C.needs_more_seeds(d['B1'], d['NM'], d['B3'])}")
    if "B1" in d:
        a, b = per_question(recs["SR"], metric, main_length, "hard"), per_question(recs["B1"], metric, main_length, "hard")
        keys = sorted(set(a) & set(b))
        if keys:
            dd = discordance([np.mean(a[k]) for k in keys], [np.mean(b[k]) for k in keys])
            out.append(f"- discordance d(SR, B1) @{main_length // 1000}K = {dd:.3f}; MDE(n={len(keys)}) = "
                       f"{mde(dd, len(keys)):.2f}; sample-size rule → n = "
                       f"{sample_size_rule(dd, cfg.sample_size_options, cfg.mde_target)}")
    if v1 is not None and v3 is not None and all(x in d for x in ("NM", "B0", "B1")):
        for s_ in C.fallback_statements(v1, d["NM"], d["B0"], d["B1"], v3):
            out.append(f"- fallback: {s_}")
    return "\n".join(out)


# ----------------------------------------------------------------------------- stage reports
def filter_sets(records: Iterable[dict], prefixes: Sequence[str] | None) -> list[dict]:
    """Keep records whose data-set tag starts with one of ``prefixes`` (None = all)."""
    if not prefixes:
        return list(records)
    return [r for r in records if any(str(r.get("set", "")).startswith(p) for p in prefixes)]


def mean_metric(rs: Sequence[dict], metric: str, length: int | None = None, noise: str | None = None) -> float | None:
    pq = per_question(rs, metric, length, noise)
    return 100 * float(np.mean([np.mean(v) for v in pq.values()])) if pq else None


def s0_report(recs: dict[str, list[dict]], cfg: EvalConfig | None = None, main_length: int = 128_000,
              g2_lengths: Sequence[int] = (64_000, 128_000), metric: str = "em") -> str:
    """Gates G1 (with Π) and G2 (ID decoding), from the zero-shot rows on dev."""
    cfg = cfg or EvalConfig()
    out = ["## S0 gates"]
    g1 = ("G1-b", "G1-b'", "G1-d")
    have = [x for x in g1 if _has(recs, x, main_length, None, metric)]
    if len(have) == 3:
        b, bp, dd = (per_question(recs[x], metric, main_length) for x in g1)
        cl = clusters(sum((recs[x] for x in g1), []))
        b_minus_d = cluster_bootstrap_delta(b, dd, cl, n_boot=cfg.bootstrap_samples)
        pi = cluster_bootstrap_delta(b, bp, cl, n_boot=cfg.bootstrap_samples)
        for x in g1:
            out.append(f"- {x}: {metric} = {_fmt(mean_metric(recs[x], metric, main_length))}")
        out += [str(v) for v in C.gate_g1(b_minus_d, pi)]
        keys = sorted(set(b) & set(dd))
        if keys:
            d_ = discordance([np.mean(b[k]) for k in keys], [np.mean(dd[k]) for k in keys])
            out.append(f"- early discordance estimate d((b),(d)) = {d_:.3f} → sample-size rule n = "
                       f"{sample_size_rule(d_, cfg.sample_size_options, cfg.mde_target)} (re-checked at S3 on SR vs B1)")
    else:
        out.append(f"- G1: need {list(g1)} at {main_length // 1000}K, have {have}")
    out.append("")
    out.append("| Recall@3 (round 1) | " + " | ".join(f"{L // 1000}K" for L in g2_lengths) + " |")
    out.append("|---|" + "---|" * len(g2_lengths))
    vals: dict[str, dict[int, float | None]] = {}
    for x in ("G2-full", "G2-greedy", "G2-bm25", "G2-dense"):
        if x not in recs:
            continue
        vals[x] = {L: mean_metric(recs[x], "recall3_r1", L) for L in g2_lengths}
        out.append(f"| {x} | " + " | ".join(_fmt(vals[x][L]) for L in g2_lengths) + " |")
    if "G2-full" in vals and "G2-greedy" in vals:
        def avg(v):
            xs = [x for x in v.values() if x is not None]
            return sum(xs) / len(xs) if xs else 0.0
        out.append(str(C.gate_g2(avg(vals["G2-full"]) / 100, avg(vals["G2-greedy"]) / 100)))
    else:
        out.append("- G2: need G2-full and G2-greedy")
    return "\n".join(out)


def s3_report(recs: dict[str, list[dict]], cfg: EvalConfig | None = None, main_length: int = 128_000,
              metric: str = "em") -> str:
    """Decision point after S3 (dev 128K): continue to ReST-EM or stop at SFT; sample-size rule."""
    cfg = cfg or EvalConfig()
    out = ["## S3 decision (dev)"]
    need = [x for x in ("SR", "B1", "B0") if not _has(recs, x, main_length, metric=metric)]
    if need:
        out.append(f"- missing at dev {main_length // 1000}K (hard): {need}")
        return "\n".join(out)
    d_b1 = delta(recs, "SR", "B1", main_length, "hard", metric, cfg.bootstrap_samples)
    d_b0 = delta(recs, "SR", "B0", main_length, "hard", metric, cfg.bootstrap_samples)
    out.append(str(C.s3_decision(d_b1, d_b0)))
    a, b = per_question(recs["SR"], metric, main_length, "hard"), per_question(recs["B1"], metric, main_length, "hard")
    keys = sorted(set(a) & set(b))
    dd = discordance([np.mean(a[k]) for k in keys], [np.mean(b[k]) for k in keys])
    n = sample_size_rule(dd, cfg.sample_size_options, cfg.mde_target)
    out.append(f"- d(SR, B1) @ dev {main_length // 1000}K = {dd:.3f} → sample-size rule at 128K: n = {n} "
               f"(MDE {mde(dd, n):.2f}); " + ("run test_extra_128k" if n > cfg.sample_size_options[0] else
                                                "1,000 questions are enough"))
    if "NM" in recs and _has(recs, "NM", main_length, metric=metric):
        out.append(f"- ΔNM(dev {main_length // 1000}K) {delta(recs, 'SR', 'NM', main_length, 'hard', metric, cfg.bootstrap_samples)}")
    return "\n".join(out)


def external_table(recs: dict[str, list[dict]], metric: str = "em") -> str:
    """Benchmark × length table (external files), mean over questions and samples."""
    cols = sorted({(r.get("dataset", ""), r.get("length", 0)) for rs in recs.values() for r in rs})
    if not cols:
        return "(no records)"
    head = "| system | " + " | ".join(f"{d}@{L // 1000}K" if L else d for d, L in cols) + " | mean |"
    lines = [head, "|" + "---|" * (len(cols) + 2)]
    for sysname, rs in recs.items():
        cells, vals = [], []
        for d, L in cols:
            sub = [r for r in rs if r.get("dataset", "") == d and r.get("length", 0) == L]
            v = mean_metric(sub, metric) if sub else None
            cells.append(_fmt(v))
            if v is not None:
                vals.append(v)
        lines.append(f"| {sysname} | " + " | ".join(cells) + f" | {_fmt(sum(vals) / len(vals) if vals else None)} |")
    return "\n".join(lines)


_LB_KEY = {"hotpotqa": "hotpotqa", "2wikimqa": "2wiki", "2wiki": "2wiki", "musique": "musique"}


def calibration_report(recs: dict[str, list[dict]], cfg: EvalConfig | None = None, metric: str = "judge",
                       system: str = "B0") -> str:
    """Harness calibration (S0): our run of the cited paper's base model vs the paper's numbers."""
    cfg = cfg or EvalConfig()
    out = ["## Harness calibration (tolerance %.1f points)" % cfg.harness_tolerance]
    rs = recs.get(system, [])
    lb = {}
    for r in rs:
        ds = str(r.get("dataset", ""))
        if ds.startswith("longbench-"):
            key = _LB_KEY.get(ds.split("-", 1)[1])
            if key:
                lb.setdefault(key, []).append(r)
    if lb:
        own = {k: mean_metric(v, metric) for k, v in lb.items()}
        own = {k: v for k, v in own.items() if v is not None}
        out.append(f"- LongBench ({system}, {metric}): " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(own.items())))
        out.append(str(C.harness_calibration(own, C.CALIBRATION_ANCHORS["longbench"], cfg.harness_tolerance)))
    fr = [r for r in rs if str(r.get("dataset", "")).startswith("frames")]
    if fr:
        v = mean_metric(fr, metric)
        out.append(str(C.harness_calibration({"all": v}, C.CALIBRATION_ANCHORS["frames"], cfg.harness_tolerance)))
    if not lb and not fr:
        out.append(f"- no LongBench / FRAMES records of {system}")
    return "\n".join(out)


def _memagent_by_length(rs: Sequence[dict], metric: str) -> dict[str, float]:
    out = {}
    for L in sorted({r.get("length", 0) for r in rs}):
        v = mean_metric([r for r in rs if r.get("length", 0) == L], metric)
        if v is not None:
            out[f"{L // 1000}K"] = v
    return out


def q_report(recs: dict[str, list[dict]], cfg: EvalConfig | None = None, metric: str = "sub_em") -> str:
    """Gates Q1–Q3 of the Qwen3.5 branch (HotpotQA, MemAgent file)."""
    cfg = cfg or EvalConfig()
    out = ["## Qwen3.5 branch gates (HotpotQA, MemAgent file)"]
    mem = lambda name: [r for r in recs.get(name, []) if str(r.get("dataset", "")).startswith("memagent")]  # noqa: E731
    q1 = _memagent_by_length(mem("Q1-oracle"), metric)
    out.append(str(C.gate_q1(q1)) + f"  per length: {q1}" if q1 else "- Q1: no Q1-oracle records")
    q2a, q2b = mean_metric(recs.get("Q2-full", []), "recall3_r1"), mean_metric(recs.get("G2-full", []), "recall3_r1")
    out.append(f"- Q2 (record only): zero-shot Recall@3 Qwen3.5 {_fmt(q2a)} vs Qwen3-4B {_fmt(q2b)}")
    b035 = _memagent_by_length(mem("B0-3.5"), metric)
    if b035:
        out.append(str(C.gate_q3(sum(b035.values()) / len(b035), tol=cfg.harness_tolerance)) + f"  per length: {b035}")
    else:
        out.append("- Q3: no B0-3.5 records on the MemAgent file")
    return "\n".join(out)


def _p_from_ci(ci: DeltaCI) -> float:
    """Approximate one-sided p-value from a symmetric-ish bootstrap CI (normal approximation)."""
    from scipy.stats import norm

    se = (ci.hi - ci.lo) / (2 * 1.96) if ci.hi > ci.lo else 1e-9
    return float(1 - norm.cdf(ci.delta / se))
