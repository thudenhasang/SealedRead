import random

import pytest

from sealedread.data.context_builder import ContextBuilder, DocumentPool
from sealedread.data.synthetic import make_synthetic
from sealedread.tokenization import CharTokenizer


@pytest.fixture(scope="session")
def tok():
    return CharTokenizer()


@pytest.fixture(scope="session")
def raws():
    return make_synthetic(30, seed=1)


@pytest.fixture(scope="session")
def builder(tok, raws):
    return ContextBuilder(tok, DocumentPool.from_raw(raws), max_chunk_tokens=200, min_chunk_tokens=20, n_bm25=3)


@pytest.fixture(scope="session")
def examples(builder, raws):
    return [builder.build(r, 2500, "hard", random.Random(i)) for i, r in enumerate(raws[:8])]


@pytest.fixture(scope="session")
def tiny_model(tok):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from sealedread.smoke import tiny_model as mk

    return mk(tok.vocab_size, seed=0)
