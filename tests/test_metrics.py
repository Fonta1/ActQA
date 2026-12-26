import pytest

from actqa.evaluation.gold import Category
from actqa.evaluation.metrics import recall_at_k, reciprocal_rank

RANKING = ["art5", "rct8", "rct6", "rct1", "art3"]


@pytest.mark.parametrize(
    ("retrieved", "relevant", "k", "category", "expected"),
    [
        (RANKING, ("rct8",), 5, Category.SINGLE, 1.0),
        (RANKING, ("rct8",), 1, Category.SINGLE, 0.0),
        (RANKING, ("rct8", "rct1"), 3, Category.SINGLE, 1.0),
        (RANKING, ("art99",), 5, Category.SINGLE, 0.0),
        ([], ("rct8",), 5, Category.SINGLE, 0.0),
        (RANKING, ("rct8", "rct1"), 3, Category.MULTI, 0.5),
        (RANKING, ("rct8", "rct1"), 5, Category.MULTI, 1.0),
        (RANKING, ("rct8", "rct1", "art99"), 10, Category.MULTI, 2 / 3),
        (RANKING, ("rct8", "rct8", "rct1"), 3, Category.MULTI, 0.5),
        ([], ("rct8", "rct1"), 5, Category.MULTI, 0.0),
    ],
    ids=[
        "single-hit",
        "single-hit-past-k",
        "single-one-of-two-is-enough",
        "single-miss",
        "single-empty-ranking",
        "multi-half",
        "multi-all",
        "multi-k-past-the-list",
        "multi-duplicate-labels",
        "multi-empty-ranking",
    ],
)
def test_recall_at_k(
    retrieved: list[str],
    relevant: tuple[str, ...],
    k: int,
    category: Category,
    expected: float,
) -> None:
    assert recall_at_k(retrieved, relevant, k, category) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("relevant", "k", "match"),
    [
        ((), 5, "relevant chunks"),
        (("rct8",), 0, "positive"),
        (("rct8",), -1, "positive"),
    ],
    ids=["no-labels", "k-zero", "k-negative"],
)
def test_recall_at_k_rejects_bad_input(
    relevant: tuple[str, ...], k: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        recall_at_k(RANKING, relevant, k, Category.SINGLE)


@pytest.mark.parametrize(
    ("retrieved", "relevant", "k", "expected"),
    [
        (RANKING, ("art5",), 5, 1.0),
        (RANKING, ("rct8",), 5, 1 / 2),
        (RANKING, ("rct1", "rct8"), 5, 1 / 2),
        (RANKING, ("rct1",), 5, 1 / 4),
        (RANKING, ("rct1",), 3, 0.0),
        (RANKING, ("art99",), 5, 0.0),
        ([], ("rct8",), 5, 0.0),
    ],
    ids=[
        "first",
        "second",
        "first-relevant-counts",
        "fourth",
        "past-k",
        "miss",
        "empty-ranking",
    ],
)
def test_reciprocal_rank(
    retrieved: list[str], relevant: tuple[str, ...], k: int, expected: float
) -> None:
    assert reciprocal_rank(retrieved, relevant, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("relevant", "k", "match"),
    [
        ((), 5, "relevant chunks"),
        (("rct8",), 0, "positive"),
        (("rct8",), -1, "positive"),
    ],
    ids=["no-labels", "k-zero", "k-negative"],
)
def test_reciprocal_rank_rejects_bad_input(
    relevant: tuple[str, ...], k: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        reciprocal_rank(RANKING, relevant, k)
