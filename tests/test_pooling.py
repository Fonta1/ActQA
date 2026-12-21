import pytest

from actqa.gold import Category, GoldQuestion, Source, Wording
from actqa.pooling import build_pools


class FakeRetriever:
    """Returns fixed results per query and records every call."""

    def __init__(self, results: dict[str, list[str]]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        self.calls.append((query, k))
        return [(chunk_id, 1.0) for chunk_id in self.results.get(query, [])[:k]]


def _pair(pair: str, relevant: tuple[str, ...]) -> list[GoldQuestion]:
    """Both wordings of a pair; the questions are named after the pair."""
    return [
        GoldQuestion(
            id=f"{pair}-{suffix}",
            pair=pair,
            wording=wording,
            question=f"{pair} {suffix}",
            relevant=relevant,
            category=Category.SINGLE,
            source=Source(pair[:3]),
        )
        for wording, suffix in [(Wording.LEXICAL, "lex"), (Wording.PARAPHRASE, "user")]
    ]


@pytest.fixture
def questions() -> list[GoldQuestion]:
    return _pair("art01", ("art3",)) + _pair("anx01", ("anxIII",))


def test_pool_is_union_over_retrievers_and_wordings(
    questions: list[GoldQuestion],
) -> None:
    bm25 = FakeRetriever({"art01 lex": ["art5", "art3"], "art01 user": ["art26"]})
    dense = FakeRetriever({"art01 lex": ["art5"], "art01 user": ["art4"]})

    pools = build_pools(questions, {"bm25": bm25, "dense": dense})

    # art3 is already labelled; art5 is found twice but listed once.
    assert pools["art01"] == ["art26", "art4", "art5"]


def test_pools_are_kept_per_pair(questions: list[GoldQuestion]) -> None:
    retriever = FakeRetriever({"art01 lex": ["art5"], "anx01 lex": ["anxIV"]})

    pools = build_pools(questions, {"bm25": retriever})

    assert pools == {"art01": ["art5"], "anx01": ["anxIV"]}


def test_pooled_chunks_are_excluded_only_for_their_pair(
    questions: list[GoldQuestion],
) -> None:
    retriever = FakeRetriever({"art01 lex": ["art5", "art6"], "anx01 lex": ["art5"]})

    pools = build_pools(questions, {"bm25": retriever}, pooled={"art01": {"art5"}})

    assert pools == {"art01": ["art6"], "anx01": ["art5"]}


def test_pair_with_nothing_new_has_an_empty_pool(
    questions: list[GoldQuestion],
) -> None:
    retriever = FakeRetriever({"art01 lex": ["art3"]})

    pools = build_pools(questions, {"bm25": retriever})

    assert pools["art01"] == []


def test_every_question_is_searched_once_per_retriever_with_k(
    questions: list[GoldQuestion],
) -> None:
    bm25 = FakeRetriever({})
    dense = FakeRetriever({})

    build_pools(questions, {"bm25": bm25, "dense": dense}, k=5)

    expected = [(q.question, 5) for q in questions]
    assert bm25.calls == expected
    assert dense.calls == expected


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(questions: list[GoldQuestion], k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        build_pools(questions, {"bm25": FakeRetriever({})}, k=k)


def test_no_retrievers(questions: list[GoldQuestion]) -> None:
    with pytest.raises(ValueError, match="at least one retriever"):
        build_pools(questions, {})
