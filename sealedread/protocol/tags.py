"""The four-tag protocol (Mục 3.2).

| tag          | sees C? | role |
|--------------|---------|------|
| <reason>     | no      | synthesise, check pasted passages, drop irrelevant ones, state what is missing; if more is needed end with ``Look up: ...`` |
| <locate>     | yes     | only 1–3 distinct IDs that exist in C and are not yet pasted (grammar-enforced). Opened by the reasoning stream, closed by the locate stream |
| <knowledge>  | —       | engine pastes the selected chunks verbatim, in their order in C |
| <answer>     | no      | final answer, as short as possible |
"""
from __future__ import annotations

import re

REASON_OPEN = "<reason>"
REASON_CLOSE = "</reason>"
LOCATE_OPEN = "<locate>"
LOCATE_CLOSE = "</locate>"
KNOWLEDGE_OPEN = "<knowledge>"
KNOWLEDGE_CLOSE = "</knowledge>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
LOOKUP_PREFIX = "Look up:"

LABEL_RE = re.compile(r"\[\[S_(\d{1,4})\]\]")
_LOOKUP_RE = re.compile(r"Look up:\s*(.+)")


def id_label(cid: int) -> str:
    return f"[[S_{cid}]]"


def extract_lookup(reason_text: str) -> str | None:
    """Return the text of the last ``Look up:`` line of a reason block (None if absent)."""
    m = None
    for m in _LOOKUP_RE.finditer(reason_text):
        pass
    return m.group(1).strip() if m else None


def strip_lookup(reason_text: str) -> str:
    return "\n".join(l for l in reason_text.split("\n") if not l.strip().startswith(LOOKUP_PREFIX)).strip()
