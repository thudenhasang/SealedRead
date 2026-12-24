"""Pre-training data checks with pre-registered thresholds (Mục 4, "Kiểm tra trước huấn luyện").

(1) ≥ 99% of supporting facts map into G;
(2) closed-book accuracy ≤ 15% on dev and ≤ 2% on the counterfactual set;
(3) a classifier using only surface features separates gold from distractor chunks with AUC ≤ 0.60
    (if the "section" field leaks, re-sample distractors to match its distribution);
(4) ≥ 99% of examples have no leaked distractor, per (length, noise level) bucket;
(5) the number of hard distractors per bucket matches the design.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .leakage import leaks_answer
from .types import BM25_NOISE, DISTRACTOR_KINDS, GOLD, HARD, PAD, Chunk, Example


@dataclass
class CheckResult:
    name: str
    value: float
    threshold: str
    passed: bool
    details: dict = field(default_factory=dict)

    def __str__(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        return f"[{mark}] {self.name}: {self.value:.4f} (threshold {self.threshold})"


def check_support_mapping(examples: Iterable[Example], threshold: float = 0.99) -> CheckResult:
    tot = mapped = 0
    for e in examples:
        tot += e.meta.get("n_support_facts", 0)
        mapped += e.meta.get("n_support_mapped", 0)
    rate = mapped / tot if tot else 1.0
    return CheckResult("(1) supporting facts mapped into G", rate, f">= {threshold}", rate >= threshold,
                       {"facts": tot, "mapped": mapped})


def check_closed_book(correct_dev: Iterable[bool], correct_cf: Iterable[bool], max_dev: float = 0.15,
                      max_cf: float = 0.02) -> list[CheckResult]:
    d = list(correct_dev)
    c = list(correct_cf)
    acc_d = float(np.mean(d)) if d else 0.0
    acc_c = float(np.mean(c)) if c else 0.0
    return [CheckResult("(2a) closed-book accuracy on dev", acc_d, f"<= {max_dev}", acc_d <= max_dev, {"n": len(d)}),
            CheckResult("(2b) closed-book accuracy on counterfactual", acc_c, f"<= {max_cf}", acc_c <= max_cf,
                        {"n": len(c)})]


def surface_features(c: Chunk) -> list[float]:
    text = c.text
    words = text.split()
    n_w = max(1, len(words))
    return [
        float(c.n_tokens),
        float(len(words)),
        float(len(re.findall(r"[.!?](\s|$)", text))),
        sum(ch.isdigit() for ch in text) / max(1, len(text)),
        sum(w[:1].isupper() for w in words) / n_w,
        sum(ch in ",;:()\"'" for ch in text) / max(1, len(text)),
        float(len(c.title.split())),
        1.0 if c.section else 0.0,
        float(np.mean([len(w) for w in words])) if words else 0.0,
        float(min(c.sent_ids) if c.sent_ids else 0),
    ]


def check_surface_classifier(examples: Iterable[Example], max_auc: float = 0.60, seed: int = 0,
                             max_per_class: int = 20_000) -> CheckResult:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    X, y = [], []
    n_pos = n_neg = 0
    for e in examples:
        for c in e.chunks:
            if c.kind == GOLD and n_pos < max_per_class:
                X.append(surface_features(c)); y.append(1); n_pos += 1
            elif c.kind in DISTRACTOR_KINDS and n_neg < max_per_class:
                X.append(surface_features(c)); y.append(0); n_neg += 1
    if n_pos < 10 or n_neg < 10:
        return CheckResult("(3) surface classifier AUC gold vs distractor", float("nan"), f"<= {max_auc}", False,
                           {"reason": "too few samples"})
    X_arr, y_arr = np.asarray(X), np.asarray(y)
    scores = np.zeros(len(y_arr))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in skf.split(X_arr, y_arr):
        sc = StandardScaler().fit(X_arr[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(X_arr[tr]), y_arr[tr])
        scores[te] = clf.predict_proba(sc.transform(X_arr[te]))[:, 1]
    auc = float(roc_auc_score(y_arr, scores))
    return CheckResult("(3) surface classifier AUC gold vs distractor", auc, f"<= {max_auc}", auc <= max_auc,
                       {"n_gold": n_pos, "n_distractor": n_neg})


def _length_bucket(L: int) -> int | str:
    """Eval lengths are round numbers (8000, 32000, …) and are checked one by one; train lengths are drawn
    uniformly from a range, so each exact value holds only a few examples and one miss would fail the bucket."""
    return L if L % 1000 == 0 else "train-range"


def check_no_leak(examples: Iterable[Example], threshold: float = 0.99) -> list[CheckResult]:
    buckets: dict[tuple[int | str, str], list[bool]] = defaultdict(list)
    for e in examples:
        clean = True
        for c in e.chunks:
            if c.kind in DISTRACTOR_KINDS or c.kind == PAD:
                if leaks_answer(f"{c.title} {c.text}", e.answer, e.answer_type, e.aliases):
                    clean = False
                    break
        buckets[(_length_bucket(e.target_length), e.noise_level)].append(clean)
    out = []
    for (L, lvl), vals in sorted(buckets.items(), key=lambda kv: (str(kv[0][0]).zfill(12), kv[0][1])):
        r = float(np.mean(vals))
        out.append(CheckResult(f"(4) no leaked distractor @ {L}/{lvl}", r, f">= {threshold}", r >= threshold,
                               {"n": len(vals)}))
    return out


def check_hard_distractors(examples: Iterable[Example], expected_bm25: int = 8) -> list[CheckResult]:
    buckets: dict[tuple[int | str, str], list[tuple[int, int]]] = defaultdict(list)
    for e in examples:
        n_b = len({c.doc_id for c in e.chunks if c.kind == BM25_NOISE})
        n_h = len({c.doc_id for c in e.chunks if c.kind == HARD})
        buckets[(_length_bucket(e.target_length), e.noise_level)].append((n_b, n_h))
    out = []
    for (L, lvl), vals in sorted(buckets.items(), key=lambda kv: (str(kv[0][0]).zfill(12), kv[0][1])):
        if lvl == "hard":
            ok = float(np.mean([b == expected_bm25 and h > 0 for b, h in vals]))
            thr = f"all {expected_bm25} BM25 + original distractors"
        else:
            ok = float(np.mean([b == 0 and h == 0 for b, h in vals]))
            thr = "no distractors (easy = padding only)"
        out.append(CheckResult(f"(5) hard-distractor design @ {L}/{lvl}", ok, thr, ok >= 0.99,
                               {"mean_bm25_docs": float(np.mean([v[0] for v in vals])),
                                "mean_hard_docs": float(np.mean([v[1] for v in vals]))}))
    return out


def run_all_checks(examples: list[Example], closed_book_dev: list[bool] | None = None,
                   closed_book_cf: list[bool] | None = None) -> list[CheckResult]:
    res = [check_support_mapping(examples)]
    if closed_book_dev is not None or closed_book_cf is not None:
        res += check_closed_book(closed_book_dev or [], closed_book_cf or [])
    res.append(check_surface_classifier(examples))
    res += check_no_leak(examples)
    res += check_hard_distractors(examples)
    return res
