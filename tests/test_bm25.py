import math

import pytest

from actqa.bm25 import BM25, tokenize
from actqa.corpus import Chunk


@pytest.fixture
def fake_corpus() -> list[Chunk]:
    """Three tiny chunks whose BM25 statistics are easy to compute by hand."""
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
def test_tokenize(text, expected):
    result = tokenize(text)

    assert result == expected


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

    results = bm25.search("the deployer")

    assert bm25.k1 == k1
    assert bm25.b == b
    assert len(results) == 3
    assert all(math.isfinite(score) and score > 0 for _, score in results)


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


def _expected_score(tf: int, length: int, df: int) -> float:
    """BM25 contribution of one query term, for the fake corpus (N=3, avgdl=7/3)."""
    n, avgdl, k1, b = 3, 7 / 3, 1.2, 0.75
    idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
    k = k1 * (1 - b + b * length / avgdl)
    return idf * tf * (k1 + 1) / (tf + k)


def test_search_scores_and_ranks(fake_corpus):
    bm25 = BM25(fake_corpus)

    results = bm25.search("deployer")

    assert [chunk_id for chunk_id, _ in results] == ["art3", "art5"]
    assert [score for _, score in results] == pytest.approx(
        [_expected_score(tf=1, length=2, df=2), _expected_score(tf=1, length=3, df=2)]
    )
    assert results[0][1] == pytest.approx(0.499, abs=1e-3)  # hand computation
    assert results[1][1] == pytest.approx(0.421, abs=1e-3)


def test_search_omits_chunks_without_query_terms(fake_corpus):
    bm25 = BM25(fake_corpus)

    assert "art4" not in [chunk_id for chunk_id, _ in bm25.search("deployer")]
    assert bm25.search("sandbox") == []


def test_search_sums_over_query_terms(fake_corpus):
    bm25 = BM25(fake_corpus)

    results = dict(bm25.search("the deployer"))

    the_term = _expected_score(tf=1, length=2, df=3)
    deployer_term = _expected_score(tf=1, length=2, df=2)
    assert results["art3"] == pytest.approx(the_term + deployer_term)


def test_search_breaks_ties_by_corpus_order(fake_corpus):
    bm25 = BM25(fake_corpus)

    results = bm25.search("the")

    # art5 has "the" twice; art3 and art4 tie and keep corpus order
    assert [chunk_id for chunk_id, _ in results] == ["art5", "art3", "art4"]


def test_search_returns_at_most_k_results(fake_corpus):
    bm25 = BM25(fake_corpus)

    assert len(bm25.search("the", k=2)) == 2
    assert len(bm25.search("the", k=10)) == 3


@pytest.mark.parametrize(
    ("query", "k", "match"),
    [
        ("", 10, "Empty query"),
        ("?!", 10, "Empty query"),
        ("deployer", 0, "k"),
        ("deployer", -1, "k"),
    ],
    ids=["empty-string", "no-tokens", "zero-k", "negative-k"],
)
def test_search_rejects_invalid_input(fake_corpus, query, k, match):
    bm25 = BM25(fake_corpus)

    with pytest.raises(ValueError, match=match):
        bm25.search(query, k=k)
