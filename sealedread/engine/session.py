"""One solution = one session (Mục 3.2 state machine, Mục 3.3 two streams, Mục 3.4 ID decoding).

State machine: the solution opens with <reason>; after every </reason> only <locate> or
<answer> may be opened (the choice is made by the reasoning stream); after </locate> the
engine inserts <knowledge> and forces <reason>. Defaults K = 3 IDs per round and
R_max = 8 rounds (≤ 24 pasted chunks). Pasted chunks leave the ID grammar. Each tag has a
token cap (reason 512, answer 64).

Sessions are generators: they ``yield`` :class:`GenerateRequest` / :class:`ScoreRequest`
and receive the results, so a driver can batch requests across many concurrent sessions.

Modes
-----
``sealed`` (SealedRead): R = A ⊕ Q ⊕ Q' ⊕ T' ⊕ H, F = A ⊕ Q ⊕ C ⊕ Q' ⊕ T' ⊕ H+.
``nm`` (no mask): a single stream A ⊕ Q ⊕ C ⊕ Q' ⊕ T' ⊕ H+ both reasons and locates.
``frame="full"``: sealed, but R's positions after Q skip |C| (analysis of mask vs. position).

Zero-shot rows (gates G1/G2) use ``force_locate``: ``first`` opens <locate> in round 1 without
asking the model, ``until_exhausted`` keeps opening it until the selector is exhausted (oracle:
all gold chunks pasted). Ablation ``locate_view="last_reason"``: F only sees the last <reason>.

Every transcript records ``stats["tokenizer"]`` (tokenizer fingerprint): recorded token IDs are
reused for training only by a model with the same tokenizer (see ``StreamRenderer``).
"""
from __future__ import annotations

import math
import random
import re
from typing import Generator

from ..config import EngineConfig
from ..data.types import DISTRACTOR_KINDS, Example
from ..protocol.prompts import EncodedPrompt
from ..protocol.render import Pieces
from ..protocol.tags import ANSWER_CLOSE, REASON_CLOSE, extract_lookup
from ..protocol.transcript import Transcript
from ..tokenization import END_MARKERS, stop_token_ids, tokenizer_fingerprint
from ..utils import logsumexp
from .backend import Backend, GenerateRequest, ScoreRequest, Stream, TokenTrie
from .selectors import ModelSelector, SelectionState, Selector

Request = GenerateRequest | ScoreRequest


def _sample_index(scores: list[float], temperature: float, rng: random.Random) -> int:
    if temperature <= 0:
        return max(range(len(scores)), key=lambda i: scores[i])
    m = max(scores)
    w = [math.exp((s - m) / temperature) for s in scores]
    return rng.choices(range(len(scores)), weights=w, k=1)[0]


class Session:
    def __init__(self, example: Example, prompt: EncodedPrompt, backend: Backend, cfg: EngineConfig,
                 selector: Selector | None = None, rng: random.Random | None = None, system: str = "SR",
                 teacher_forcing: Transcript | None = None) -> None:
        self.ex = example
        self.prompt = prompt
        self.backend = backend
        self.cfg = cfg
        self.selector = selector or ModelSelector()
        self.rng = rng or random.Random(0)
        self.pieces = Pieces(backend.tokenizer, cfg.block_separator)
        self.tok = backend.tokenizer
        self.transcript = Transcript(qid=example.qid, system=system)
        self.transcript.stats["tokenizer"] = tokenizer_fingerprint(self.tok)
        self._stop_ids = stop_token_ids(self.tok)
        self.state = SelectionState(example=example, pasted=set())
        self._pos = example.position_of()
        self._all_ids = example.ids
        self.F: Stream | None = None
        self.R: Stream | None = None
        self._validate()

    def _validate(self) -> None:
        """Configuration errors are raised when the session is created (they would otherwise turn
        every question into an 'invalid' transcript)."""
        cfg = self.cfg
        if cfg.force_locate not in ("none", "first", "until_exhausted"):
            raise ValueError(f"unknown force_locate {cfg.force_locate}")
        if cfg.locate_view not in ("full", "last_reason"):
            raise ValueError(f"unknown locate_view {cfg.locate_view}")
        if cfg.mode not in ("sealed", "nm"):
            raise ValueError(f"unknown mode {cfg.mode}")
        if cfg.frame not in ("compact", "full"):
            raise ValueError(f"unknown frame {cfg.frame}")
        if cfg.id_decoding not in ("full", "greedy"):
            raise ValueError(f"unknown id_decoding {cfg.id_decoding}")
        if cfg.mode == "sealed" and cfg.frame == "full" and not self.backend.supports_position_gaps:
            raise NotImplementedError("full frame requires a backend with position gaps (HF)")

    # ------------------------------------------------------------------ streams
    def _open_streams(self) -> None:
        p = self.prompt
        cfg = self.cfg
        if cfg.mode == "nm":
            s = self.backend.open_stream("NM")
            s.extend(p.F_prefix)
            self.F = self.R = s
            return
        R = self.backend.open_stream("R")
        R.extend(p.R_prefix_head)
        if cfg.frame == "full":
            R.add_gap(len(p.C))
        R.extend(p.R_prefix_tail)
        self.R = R
        if self.selector.is_model:
            F = self.backend.open_stream("F")
            F.extend(p.F_prefix)
            self.F = F

    def _both(self, ids: list[int]) -> None:
        self.R.extend(ids)
        if self.F is not None and self.F is not self.R:
            self.F.extend(ids)

    def _close(self) -> None:
        for s in {id(x): x for x in (self.F, self.R) if x is not None}.values():
            self.backend.close_stream(s)

    def _seed(self) -> int:
        return self.rng.randrange(2 ** 31 - 1)

    # ------------------------------------------------------------------ generation of a tagged block
    def _gen_block(self, cap: int, close_tag: str, close_ids: list[int]) -> Generator[Request, list[int], tuple[str, list[int], bool]]:
        gen = yield GenerateRequest(self.R, max_new_tokens=cap + len(close_ids) + 2, stop_strings=[close_tag],
                                    temperature=self.cfg.temperature, seed=self._seed())
        text = self.tok.decode(gen)
        if close_tag in text:
            content = text[: text.index(close_tag)]
            capped = False
        else:
            if gen and gen[-1] in self._stop_ids:
                gen = gen[:-1]
                text = self.tok.decode(gen)
            content = text
            capped = True
        # canonical tokens: reuse generated ids when they decode exactly to content + close tag
        n_close = len(close_ids)
        if not capped and len(gen) >= n_close and gen[-n_close:] == close_ids and \
                self.tok.decode(gen[:-n_close]) == content:
            content_ids = list(gen[:-n_close])
        else:
            content_ids = self.tok.encode(content)
        if len(content_ids) > cap:
            content_ids = content_ids[:cap]
            content = self.tok.decode(content_ids)
            capped = True
        return content, content_ids, capped

    # ------------------------------------------------------------------ ID decoding on F
    def _decode_ids(self) -> Generator[Request, list[float], list[int]]:
        cfg = self.cfg
        F = self.F
        close = self.pieces.locate_close()
        chosen: list[int] = []
        for slot in range(cfg.K):
            valid = [c for c in self._all_ids if c not in self.state.pasted and c not in chosen]
            if not valid:
                break
            cands = [self.pieces.id_piece(c, first=(slot == 0)) for c in valid]
            seqs = cands + ([close] if slot > 0 else [])
            if cfg.id_decoding == "greedy":
                pick = yield from self._greedy_walk(seqs)
                if slot > 0 and pick == len(seqs) - 1:
                    break
            else:
                labels = list(valid) + (["close"] if slot > 0 else [])
                scores = yield ScoreRequest(F, seqs, kind="ids", labels=labels)
                cand_scores = scores[: len(cands)]
                if slot > 0:
                    lp_close = scores[-1]
                    lp_cont = logsumexp(cand_scores)
                    if _sample_index([lp_cont, lp_close], cfg.temperature, self.rng) == 1:
                        break
                pick = _sample_index(cand_scores, cfg.temperature, self.rng)
            F.extend(cands[pick])
            chosen.append(valid[pick])
        F.extend(close)
        return chosen

    def _greedy_walk(self, seqs: list[list[int]]) -> Generator[Request, list[float], int]:
        """Digit-by-digit greedy decoding restricted to the grammar (comparison for gate G2)."""
        trie = TokenTrie(seqs)
        leaf_to_cand = {leaf: i for i, leaf in enumerate(trie.leaf_of)}
        prefix: list[int] = []
        children = trie.root_children
        node = -1
        while True:
            if not children:
                return leaf_to_cand[node]
            toks = list(children.keys())
            if len(toks) == 1:
                t = toks[0]
            else:
                scores = yield ScoreRequest(self.F, [prefix + [t] for t in toks], kind="greedy")
                t = toks[_sample_index(scores, self.cfg.temperature, self.rng)]
            node = children[t]
            prefix.append(t)
            # a candidate may end at an internal node (prefix of another) — prefer stopping if it is a leaf
            if node in leaf_to_cand and not trie.children[node]:
                return leaf_to_cand[node]
            if node in leaf_to_cand:
                # ambiguous: compare stopping here vs continuing — choose by next-token mass of children
                return leaf_to_cand[node]
            children = trie.children[node]

    # ------------------------------------------------------------------ main loop
    def run(self) -> Generator[Request, object, Transcript]:
        cfg, P, T = self.cfg, self.pieces, self.transcript
        self._open_streams()
        rounds = 0
        try:
            self._both(P.reason_open())
            while True:
                content, ids, capped = yield from self._gen_block(cfg.reason_cap, REASON_CLOSE, P.reason_close())
                self._both(ids + P.reason_close())
                T.add_reason(content, ids, capped)
                ids_last = ids
                lk = extract_lookup(content)
                if lk:
                    self.state.lookups.append(lk)
                # decision: <locate> or <answer>
                if rounds >= cfg.R_max or self.selector.exhausted(self.state):
                    tag = "answer"
                    T.stats["forced_answer"] = T.stats.get("forced_answer", 0) + 1
                elif cfg.force_locate == "until_exhausted" or (cfg.force_locate == "first" and rounds == 0):
                    tag = "locate"
                    T.stats["forced_locate"] = T.stats.get("forced_locate", 0) + 1
                else:
                    sc = yield ScoreRequest(self.R, [P.decision("locate"), P.decision("answer")], kind="decision",
                                            labels=["locate", "answer"])
                    tag = ("locate", "answer")[_sample_index(sc, cfg.temperature, self.rng)]
                self._both(P.decision(tag))
                if tag == "answer":
                    content, ids, capped = yield from self._gen_block(cfg.answer_cap, ANSWER_CLOSE, P.answer_close())
                    self._both(ids + P.answer_close())
                    T.add_answer(content, ids, capped)
                    break
                # <locate>
                if self.selector.is_model:
                    if cfg.locate_view == "last_reason" and self.F is not self.R:
                        # ablation: F = prefix ⊕ <reason>last</reason> <locate> (cached prefix [A][Q][C][Q'][T'])
                        self.F.truncate(len(self.prompt.F_prefix))
                        self.F.extend(P.reason_open() + list(ids_last) + P.reason_close() + P.decision("locate"))
                    chosen = yield from self._decode_ids()
                    if self.F is not self.R:
                        self.R.extend(P.locate_close())
                else:
                    chosen = [c for c in self.selector.select(self.state, cfg.K) if c not in self.state.pasted]
                    chosen = list(dict.fromkeys(chosen))[: cfg.K]
                    if self.F is self.R and self.R is not None:   # NM with an external selector writes IDs
                        for j, c in enumerate(chosen):
                            self.R.extend(P.id_piece(c, first=(j == 0)))
                    self.R.extend(P.locate_close())
                    if self.F is not None and self.F is not self.R:
                        for j, c in enumerate(chosen):
                            self.F.extend(P.id_piece(c, first=(j == 0)))
                        self.F.extend(P.locate_close())
                T.add_locate(chosen, by=self.selector.name)
                # noise injection: one hard distractor not yet pasted, ordered by its position in C
                injected: list[int] = []
                if cfg.noise_injection_prob > 0 and self.rng.random() < cfg.noise_injection_prob:
                    pool = [c.cid for c in self.ex.chunks if c.kind in DISTRACTOR_KINDS
                            and c.cid not in self.state.pasted and c.cid not in chosen]
                    if pool:
                        injected = [self.rng.choice(pool)]
                pasted_now = sorted(set(chosen) | set(injected), key=lambda i: self._pos[i])
                self.state.pasted.update(pasted_now)
                T.add_knowledge(pasted_now, injected)
                self._both(P.knowledge_block(self.ex, pasted_now) + P.reason_open())
                rounds += 1
                self.state.round = rounds
        except Exception as exc:  # protocol failure is recorded, not raised
            T.valid = False
            T.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            T.stats.update({
                "rounds": rounds, "hit_rmax": rounds >= cfg.R_max,
                "reason_capped": sum(1 for e in T.events if e["t"] == "reason" and e.get("capped")),
                "len_R": len(self.R) if self.R is not None else 0,
                "len_F": len(self.F) if self.F is not None else 0,
            })
            self._close()
        T.valid = T.answer is not None
        return T


class CoTSession:
    """Full-attention baseline: [A][Q][C][Q'][T'] → step-by-step reasoning → 'Answer: ...' (B0, B1, PC, LC)."""

    def __init__(self, example: Example, prompt: EncodedPrompt, backend: Backend, max_new_tokens: int = 4096,
                 temperature: float = 0.0, rng: random.Random | None = None, system: str = "B0",
                 include_context: bool = True, top_p: float = 1.0) -> None:
        self.ex, self.prompt, self.backend = example, prompt, backend
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.rng = rng or random.Random(0)
        self.system = system
        self.include_context = include_context
        self.top_p = top_p
        self.transcript = Transcript(qid=example.qid, system=system)
        self.transcript.stats["tokenizer"] = tokenizer_fingerprint(backend.tokenizer)

    def run(self) -> Generator[Request, object, Transcript]:
        s = self.backend.open_stream("CoT")
        p = self.prompt
        s.extend(p.F_prefix if self.include_context else p.A + p.Q + p.Qp + p.Tp)
        T = self.transcript
        try:
            gen = yield GenerateRequest(s, max_new_tokens=self.max_new_tokens, stop_strings=[],
                                        temperature=self.temperature, seed=self.rng.randrange(2 ** 31 - 1),
                                        top_p=self.top_p)
        finally:
            self.backend.close_stream(s)
        tok = self.backend.tokenizer
        stops = stop_token_ids(tok)
        ended = False
        for j, t in enumerate(gen):
            if t in stops:
                gen, ended = gen[:j], True
                break
        text = tok.decode(gen)
        for marker in END_MARKERS:   # safety net for tokenizers whose stop ids are unknown
            if marker in text:
                text, ended = text[: text.index(marker)], True
        truncated = not ended and len(gen) >= self.max_new_tokens
        T.add_reason(text, None, capped=truncated)
        ans = parse_cot_answer(text)
        T.answer = ans
        T.valid = ans is not None
        T.stats.update({"gen_tokens": len(gen), "truncated": truncated, "context_truncated": p.truncated})
        return T


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_MD = r"[\s*_#>`~]*"
_ANSWER_LINE_RE = re.compile(
    rf"(?im)^{_MD}(?:the\s+)?(?:final\s+|short\s+)?answer{_MD}(?:is)?{_MD}[:：]{_MD}(.+?)\s*$")
_ANSWER_IS_RE = re.compile(r"(?i)\b(?:the\s+)?(?:final\s+)?answer\s+is\s*[:：]?\s*(.+?)(?:\.\s*$|\.\s+|\n|$)")


def _clean_answer(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^\*+|\*+$", "", s).strip()
    s = re.sub(r"^`+|`+$", "", s).strip()
    s = s.strip("\"'“”").strip()
    if s.endswith(".") and not s.endswith("..") and not re.search(r"(?:\b[A-Za-z]\.)+$", s):
        s = s[:-1].rstrip()
    return s


def parse_cot_answer(text: str, fallback_last_line: bool = False) -> str | None:
    """Final answer of a chain of thought.

    Order: the last ``Answer: X`` line (markdown such as ``**Answer:**``, ``**Final Answer**:``,
    ``### Answer:`` is tolerated), then ``<answer>X</answer>``, ``\\boxed{X}``, then the last
    "the answer is X" sentence. Text inside ``<think>...</think>`` is ignored. With
    ``fallback_last_line`` the last non-empty line is returned as a last resort (lenient scoring
    of external benchmarks; the transcript is still marked as having no answer marker).
    """
    if not text:
        return None
    body = _THINK_RE.sub("", text)
    if "</think>" in body:                    # thinking opened by the template: keep what follows
        body = body.split("</think>")[-1]
    m = None
    for m in _ANSWER_LINE_RE.finditer(body):
        pass
    if m and _clean_answer(m.group(1)):
        return _clean_answer(m.group(1))
    m = None
    for m in re.finditer(r"<answer>(.*?)</answer>", body, re.S):
        pass
    if m:
        return m.group(1).strip()
    m = None
    for m in re.finditer(r"\\boxed\{([^}]*)\}", body):
        pass
    if m:
        return m.group(1).strip()
    m = None
    for m in _ANSWER_IS_RE.finditer(body):
        pass
    if m and _clean_answer(m.group(1)):
        return _clean_answer(m.group(1))
    if fallback_last_line:
        lines = [l for l in body.splitlines() if l.strip()]
        if lines:
            return _clean_answer(lines[-1])
    return None
