"""Download the raw data and the external benchmark files (S0).

``sealedread fetch --what raw``
    HotpotQA (distractor), 2WikiMultihopQA and MuSiQue (answerable) train / dev, from the Hugging Face
    copies at pinned revisions (the same ones the previous pipeline used), written in the official
    formats that ``data/sources.py`` reads::

        raw/hotpot_train_v1.1.json  raw/hotpot_dev_distractor_v1.json
        raw/2wiki/train.json        raw/2wiki/dev.json
        raw/musique_ans_v1.0_train.jsonl  raw/musique_ans_v1.0_dev.jsonl

``sealedread fetch --what external``
    MemAgent HotpotQA files (``eval_{50,100,200,400,800}.json``: 50 … 800 documents ≈ 7K … 112K tokens),
    LongBench multi-hop (hotpotqa / 2wikimqa / musique) and FRAMES ``test.tsv``. PARSER's 2Wiki files
    (Qwen3.5 branch only) have no public location known to this code: put them in
    ``external/parser_2wiki/`` by hand.

``sealedread fetch --what frames-articles``
    Plain text of every Wikipedia article linked by FRAMES (MediaWiki API, resumable) →
    ``external/frames/articles.json`` ({url: text}). Today's article text, not a 2024 snapshot: the
    harness calibration against LongPAS's FRAMES number checks this construction.
"""
from __future__ import annotations

import json
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Iterable

RAW_SOURCES = {
    "hotpotqa": ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab",
                 ["distractor/train-00000-of-00002.parquet", "distractor/train-00001-of-00002.parquet"],
                 ["distractor/validation-00000-of-00001.parquet"]),
    "2wiki": ("framolfese/2WikiMultihopQA", "fe713bfbd1afbca1a65246741a75890405d56a3a",
              ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
              ["data/validation-00000-of-00001.parquet"]),
    "musique": ("bdsaglam/musique", "22873a405dd809893b22ada0b499299fb612d2df",
                ["musique_ans_v1.0_train.jsonl"], ["musique_ans_v1.0_dev.jsonl"]),
}
RAW_TARGETS = {
    ("hotpotqa", "train"): "hotpot_train_v1.1.json", ("hotpotqa", "dev"): "hotpot_dev_distractor_v1.json",
    ("2wiki", "train"): "2wiki/train.json", ("2wiki", "dev"): "2wiki/dev.json",
    ("musique", "train"): "musique_ans_v1.0_train.jsonl", ("musique", "dev"): "musique_ans_v1.0_dev.jsonl",
}
MEMAGENT_REPO = "BytedTsinghua-SIA/hotpotqa"
MEMAGENT_FILES = ("eval_50.json", "eval_100.json", "eval_200.json", "eval_400.json", "eval_800.json")
LONGBENCH_REPO = "THUDM/LongBench"
LONGBENCH_TASKS = ("hotpotqa", "2wikimqa", "musique")
FRAMES_REPO = "google/frames-benchmark"
USER_AGENT = "SealedRead-research/0.1 (FRAMES context builder; python-urllib)"


# ----------------------------------------------------------------------------- raw multi-hop QA
def _seq(x) -> list:
    return list(x) if x is not None else []


def parquet_row_to_official(r: dict, dataset: str) -> dict:
    """One row of the HF parquet copy → the official HotpotQA / 2Wiki json record."""
    sf, ctx = r["supporting_facts"], r["context"]
    out = {"_id": r["id"], "question": r["question"], "answer": r["answer"], "type": r.get("type", ""),
           "supporting_facts": [[t, int(i)] for t, i in zip(_seq(sf["title"]), _seq(sf["sent_id"]))],
           "context": [[t, [str(s) for s in _seq(sents)]] for t, sents in zip(_seq(ctx["title"]), _seq(ctx["sentences"]))]}
    if dataset == "hotpotqa":
        out["level"] = r.get("level", "")
    else:
        out["evidences"] = [[str(x) for x in _seq(e)] for e in _seq(r.get("evidences"))]
    return out


def fetch_raw(out: str | Path, download: Callable | None = None) -> dict[str, int]:
    out = Path(out)
    if download is None:
        from huggingface_hub import hf_hub_download

        def download(repo, f, rev):
            return hf_hub_download(repo, f, repo_type="dataset", revision=rev)
    counts = {}
    for name, (repo, rev, train_files, dev_files) in RAW_SOURCES.items():
        for split, files in (("train", train_files), ("dev", dev_files)):
            dst = out / RAW_TARGETS[(name, split)]
            dst.parent.mkdir(parents=True, exist_ok=True)
            paths = [download(repo, f, rev) for f in files]
            if name == "musique":
                with open(dst, "w", encoding="utf-8") as fo:
                    n = 0
                    for p in paths:
                        for line in open(p, encoding="utf-8"):
                            if line.strip():
                                fo.write(line.rstrip("\n") + "\n")
                                n += 1
            else:
                import pandas as pd

                df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
                rows = [parquet_row_to_official(r, name) for r in df.to_dict("records")]
                dst.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                n = len(rows)
            counts[str(dst)] = n
            print(f"{dst}: {n} questions", flush=True)
    return counts


# ----------------------------------------------------------------------------- external benchmarks
def fetch_external(out: str | Path, snapshot: Callable | None = None) -> dict[str, list[str]]:
    out = Path(out)
    if snapshot is None:
        from huggingface_hub import snapshot_download

        def snapshot(repo, patterns):
            return snapshot_download(repo, repo_type="dataset", allow_patterns=patterns)
    got: dict[str, list[str]] = {}
    # MemAgent HotpotQA: 5 points 7K … 112K
    d = Path(snapshot(MEMAGENT_REPO, [f"*{f}" for f in MEMAGENT_FILES]))
    dst = out / "memagent_hotpotqa"
    dst.mkdir(parents=True, exist_ok=True)
    got["memagent"] = []
    for f in MEMAGENT_FILES:
        hits = sorted(d.rglob(f))
        if hits:
            shutil.copy2(hits[0], dst / f)
            got["memagent"].append(str(dst / f))
    missing = [f for f in MEMAGENT_FILES if not (dst / f).exists()]
    if missing:
        print(f"!! MemAgent: not found in {MEMAGENT_REPO}: {missing} — check the repo's file list", flush=True)
    # LongBench: data.zip → hotpotqa / 2wikimqa / musique jsonl
    d = Path(snapshot(LONGBENCH_REPO, ["data.zip"]))
    dst = out / "longbench"
    dst.mkdir(parents=True, exist_ok=True)
    got["longbench"] = []
    zips = sorted(d.rglob("data.zip"))
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            for t in LONGBENCH_TASKS:
                name = next((n for n in z.namelist() if n.endswith(f"/{t}.jsonl") or n == f"{t}.jsonl"), None)
                if name:
                    (dst / f"{t}.jsonl").write_bytes(z.read(name))
                    got["longbench"].append(str(dst / f"{t}.jsonl"))
    if len(got["longbench"]) < len(LONGBENCH_TASKS):
        print(f"!! LongBench: got {got['longbench']}", flush=True)
    # FRAMES test.tsv
    d = Path(snapshot(FRAMES_REPO, ["*.tsv"]))
    dst = out / "frames"
    dst.mkdir(parents=True, exist_ok=True)
    got["frames"] = []
    for p in sorted(d.rglob("*.tsv")):
        shutil.copy2(p, dst / p.name)
        got["frames"].append(str(dst / p.name))
    (out / "parser_2wiki").mkdir(parents=True, exist_ok=True)
    print(json.dumps(got, indent=2), flush=True)
    return got


# ----------------------------------------------------------------------------- FRAMES articles
_URL_RE = re.compile(r"https?://[^\s'\"\],]+")


def frames_links(rows: Iterable[dict]) -> list[str]:
    """Every Wikipedia URL of the FRAMES rows (``wiki_links`` list / string and ``wikipedia_link_N`` columns)."""
    seen: dict[str, None] = {}
    for r in rows:
        vals = [r.get("wiki_links") or r.get("wikipedia_links") or ""]
        vals += [v for k, v in r.items() if k and k.startswith("wikipedia_link") and v]
        for v in vals:
            urls = v if isinstance(v, list) else _URL_RE.findall(str(v))
            for u in urls:
                if "wikipedia.org/wiki/" in u:
                    seen.setdefault(u.strip(), None)
    return list(seen)


def title_of(url: str) -> str:
    t = url.split("/wiki/", 1)[1].split("#", 1)[0]
    return urllib.parse.unquote(t).replace("_", " ")


def wiki_extract(title: str, lang: str = "en", user_agent: str = USER_AGENT, timeout: float = 30.0) -> str | None:
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                                "format": "json", "formatversion": 2, "titles": title})
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{q}", headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    return pages[0].get("extract") or None


def _with_backoff(fetch: Callable[[str], str | None], title: str, retries: int, wait: float,
                  sleep_fn: Callable[[float], None]) -> str | None:
    """Wikipedia answers 429/503 when requests come too fast: wait (Retry-After, else doubling) and retry."""
    for attempt in range(retries + 1):
        try:
            return fetch(title)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == retries:
                raise
            ra = exc.headers.get("Retry-After") if exc.headers else None
            sleep_fn(float(ra) if ra and ra.isdigit() else wait * 2 ** attempt)
    return None


def fetch_frames_articles(rows: list[dict], out: str | Path, fetch: Callable[[str], str | None] | None = None,
                          sleep: float = 0.2, save_every: int = 50, retries: int = 6, backoff: float = 5.0,
                          sleep_fn: Callable[[float], None] = time.sleep) -> dict[str, int]:
    """Resumable: articles already in ``out`` are kept; failures are listed in ``out``.missing.json."""
    out = Path(out)
    arts: dict[str, str] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    fetch = fetch or wiki_extract
    missing: list[str] = []
    links = frames_links(rows)
    todo = [u for u in links if u not in arts]
    for k, u in enumerate(todo):
        try:
            txt = _with_backoff(fetch, title_of(u), retries, backoff, sleep_fn)
        except Exception as exc:  # noqa: BLE001 - network error: retry later by re-running
            print(f"!! {u}: {type(exc).__name__}: {exc}", flush=True)
            txt = None
        if txt:
            arts[u] = txt
        else:
            missing.append(u)
        if (k + 1) % save_every == 0:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(arts, ensure_ascii=False), encoding="utf-8")
            print(f"{k + 1}/{len(todo)} fetched", flush=True)
        if sleep:
            sleep_fn(sleep)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(arts, ensure_ascii=False), encoding="utf-8")
    Path(str(out) + ".missing.json").write_text(json.dumps(missing, indent=1), encoding="utf-8")
    rep = {"links": len(links), "articles": len(arts), "missing": len(missing)}
    print(json.dumps(rep), flush=True)
    return rep
