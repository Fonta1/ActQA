import math

import pytest

from actqa.bm25 import BM25, tokenize
from actqa.corpus import Chunk


@pytest.fixture
def fake_corpus() -> list[Chunk]:
    """A list of Chunks meant as a small fake corpus"""
    c1 = Chunk(kind="article", text="the deployer", number="3")
    c2 = Chunk(kind="article", text="the provider", number="4")
    c3 = Chunk(kind="article", text="the the deployer", number="5")
    return [c1, c2, c3]


VALID_CHUNKS = [Chunk(kind="article", text="the deployer", number="1")]
EMPTY_TEXT_CHUNKS = [
    Chunk(kind="article", text="?!", number="1"),
    Chunk(kind="article", text="...", number="2"),
]


@pytest.mark.parametrize(
    ("chunks", "k1", "b", "match"),
    [
        ([], 1.2, 0.75, "Empty chunk list"),
        (VALID_CHUNKS, -0.1, 0.75, "k1"),
        (VALID_CHUNKS, 1.2, -0.1, r"b must be in \[0, 1\]"),
        (VALID_CHUNKS, 1.2, 1.1, r"b must be in \[0, 1\]"),
        (EMPTY_TEXT_CHUNKS, 1.2, 0.75, "empty after tokenization"),
    ],
    ids=["no-chunks", "negative-k1", "b-below-0", "b-above-1", "all-chunks-empty"],
)
def test_bm25_rejects_invalid_input(chunks, k1, b, match):
    with pytest.raises(ValueError, match=match):
        BM25(chunks, k1=k1, b=b)


@pytest.mark.parametrize(
    ("k1", "b"),
    [(0, 0.75), (1.2, 0.0), (1.2, 1)],
    ids=["0-k1", "0-b", "1-b"],
)
def test_bm25_accepts_boundary_parameters(fake_corpus, k1, b):
    bm25 = BM25(fake_corpus, k1=k1, b=b)

    assert bm25.k1 == k1
    assert bm25.b == b


def test_bm25_index(fake_corpus):
    bm25 = BM25(fake_corpus)

    assert bm25.chunks_number == 3
    assert bm25.avg_chunk_length == pytest.approx(7 / 3)
    assert bm25.chunks_length == [2, 2, 3]
    assert bm25.tf[0] == {"the": 1, "deployer": 1}
    assert bm25.tf[1] == {"the": 1, "provider": 1}
    assert bm25.tf[2] == {"the": 2, "deployer": 1}
    assert bm25.df == {"the": 3, "deployer": 2, "provider": 1}
    assert bm25.idf == pytest.approx(
        {
            "the": math.log(0.5 / 3.5 + 1),
            "deployer": math.log(1.5 / 2.5 + 1),
            "provider": math.log(2.5 / 1.5 + 1),
        }
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Deployer", ["deployer"]),
        ("deployer,", ["deployer"]),
        ("high-risk", ["high", "risk"]),
        ("Article 3(4)", ["article", "3", "4"]),
        ("?!", []),
    ],
    ids=["lowercase", "punctuation", "hyphen", "references", "punctuation-only"],
)
def test_b25_tokenize(text, expected):
    result = tokenize(text)

    assert result == expected
