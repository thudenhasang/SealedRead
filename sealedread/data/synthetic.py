"""Synthetic two-hop questions (film → director → birthplace) in the unified raw format.

Used by unit tests, the CPU smoke pipeline and to debug the engine without downloading
HotpotQA/2Wiki/MuSiQue. The generated documents mimic Wikipedia lead paragraphs.
"""
from __future__ import annotations

import random

from .augment import fake_word
from .types import ANS_ENTITY, ANS_YESNO, Document, Hop, RawExample

CITIES = ["Porto", "Lyon", "Gdansk", "Tartu", "Bergen", "Cork", "Turin", "Ghent", "Brno", "Split", "Malmo",
          "Leeds", "Basel", "Graz", "Bilbao", "Krakow", "Riga", "Varna", "Aarhus", "Nantes"]
GENRES = ["drama", "documentary", "thriller", "comedy", "western", "musical"]
FILLER = [
    "It received mixed reviews from critics.", "The production took place over two years.",
    "Several scenes were filmed on location.", "It was later restored and re-released.",
    "The score was composed by a local orchestra.", "It premiered at a regional festival.",
]


def _person(rng: random.Random) -> str:
    return f"{fake_word(rng, 2)} {fake_word(rng, 2)}"


def _film(rng: random.Random) -> str:
    return f"The {fake_word(rng, 2)} {rng.choice(['Harbor', 'River', 'Garden', 'Winter', 'Road', 'House'])}"


def make_synthetic(n: int, seed: int = 0, split: str = "train", n_distractors: int = 6,
                   yesno_ratio: float = 0.0) -> list[RawExample]:
    rng = random.Random(seed)
    out: list[RawExample] = []
    for i in range(n):
        film, director, city = _film(rng), _person(rng), rng.choice(CITIES)
        year, born = rng.randint(1950, 2015), rng.randint(1900, 1990)
        genre = rng.choice(GENRES)
        d_film = Document(title=film, sentences=[
            f"{film} is a {year} {genre} film directed by {director}.", rng.choice(FILLER), rng.choice(FILLER)],
            doc_id=f"syn:{film}:{i}", pool=split)
        d_dir = Document(title=director, sentences=[
            f"{director} (born {born} in {city}) is a film director.", f"{director} studied at a film school.",
            rng.choice(FILLER)], doc_id=f"syn:{director}:{i}", pool=split)
        docs = [d_film, d_dir]
        for _ in range(n_distractors):
            if rng.random() < 0.5:
                other_f, other_d = _film(rng), _person(rng)
                docs.append(Document(title=other_f, sentences=[
                    f"{other_f} is a {rng.randint(1950, 2015)} {rng.choice(GENRES)} film directed by {other_d}.",
                    rng.choice(FILLER)], doc_id=f"syn:{other_f}:{i}", pool=split))
            else:
                p = _person(rng)
                c = rng.choice([x for x in CITIES if x != city])
                docs.append(Document(title=p, sentences=[
                    f"{p} (born {rng.randint(1900, 1990)} in {c}) is a film director.", rng.choice(FILLER)],
                    doc_id=f"syn:{p}:{i}", pool=split))
        if rng.random() < yesno_ratio:
            q = f"Was the director of {film} born in {city}?"
            ans, atype = "yes", ANS_YESNO
        else:
            q = f"Where was the director of {film} born?"
            ans, atype = city, ANS_ENTITY
        out.append(RawExample(
            qid=f"syn-{split}-{seed}-{i}", question=q, answer=ans, dataset="synthetic", split=split, docs=docs,
            supporting={film: [0], director: [0]},
            hops=[Hop(step=1, doc_titles=[film], bridge=director), Hop(step=2, doc_titles=[director], bridge=city)],
            answer_type=atype, qa_type="bridge"))
    return out
