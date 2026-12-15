"""LLM judge (GPT-OSS-120B) for LongBench and FRAMES, as in LongPAS.

Served through any OpenAI-compatible endpoint (e.g. ``vllm serve openai/gpt-oss-120b``).
The prompt below is the default; replace it with the exact LongPAS judge prompt at S0
(``JudgeConfig.prompt``) so that calibration numbers are comparable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_JUDGE_PROMPT = (
    "You are grading an answer to a question. Decide whether the predicted answer is semantically equivalent "
    "to (or fully contains) the reference answer. Minor formatting differences are fine; missing or wrong "
    "facts are not.\n\nQuestion: {question}\nReference answer: {reference}\nPredicted answer: {prediction}\n\n"
    "Reply with exactly one word: CORRECT or INCORRECT."
)


@dataclass
class JudgeConfig:
    model: str = "openai/gpt-oss-120b"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    prompt: str = DEFAULT_JUDGE_PROMPT
    temperature: float = 0.0
    max_tokens: int = 2048


class LLMJudge:
    def __init__(self, cfg: JudgeConfig | None = None) -> None:
        from openai import OpenAI

        self.cfg = cfg or JudgeConfig()
        # retries: one failed HTTP call must not throw away hours of generated answers
        self.client = OpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key, max_retries=8, timeout=600)
        self._cache: dict[tuple[str, str, str], bool] = {}

    def grade(self, question: str, reference: str, prediction: str | None) -> bool:
        if prediction is None or not prediction.strip():
            return False
        key = (question, reference, prediction)
        if key in self._cache:
            return self._cache[key]
        msg = self.cfg.prompt.format(question=question, reference=reference, prediction=prediction)
        r = self.client.chat.completions.create(model=self.cfg.model, temperature=self.cfg.temperature,
                                                max_tokens=self.cfg.max_tokens,
                                                messages=[{"role": "user", "content": msg}])
        verdict = parse_verdict(r.choices[0].message.content or "")
        self._cache[key] = verdict
        return verdict


def parse_verdict(text: str) -> bool:
    t = text.strip().upper()
    m = re.findall(r"\b(INCORRECT|CORRECT)\b", t)
    return bool(m) and m[-1] == "CORRECT"
