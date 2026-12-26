import pytest

pd = pytest.importorskip("pandas")

from conftest import MakePair  # noqa: E402

from actqa.evaluation.gold import Category, Wording  # noqa: E402
from actqa.evaluation.report import (  # noqa: E402
    Metric,
    format_table,
    long_chunk_pairs,
    mean_ci,
    score_questions,
    summary_table,
)

# Per pair: (lexical, paraphrase) recall for each retriever. Worked by hand:
# bm25: lexical 2/3, paraphrase 1/3, gain -1/3; bge: gain +1/3;
# bge - bm25 gain, pair by pair: [1, 0, 1], so 2/3.
_SCORES = {
    ("bm25", "p1"): (1.0, 0.0),
    ("bm25", "p2"): (1.0, 1.0),
    ("bm25", "p3"): (0.0, 0.0),
    ("bge", "p1"): (1.0, 1.0),
    ("bge", "p2"): (1.0, 1.0),
    ("bge", "p3"): (0.0, 1.0),
}


@pytest.fixture
def scores():
    rows = []
    for (retriever, pair), (lexical, paraphrase) in _SCORES.items():
        rows.append(
            {
                "retriever": retriever,
                "pair": pair,
                "wording": Wording.LEXICAL,
                "recall": lexical,
            }
        )
        rows.append(
            {
                "retriever": retriever,
                "pair": pair,
                "wording": Wording.PARAPHRASE,
                "recall": paraphrase,
            }
        )
    return pd.DataFrame(rows)


def test_score_questions(make_pair: MakePair) -> None:
    questions = make_pair("rct01", ("rct1", "rct8"))
    rankings = {
        "bm25": {"rct01-lex": ["rct1", "art5"], "rct01-user": ["art5", "rct8"]},
        "bge": {"rct01-lex": ["art5"], "rct01-user": []},
    }

    scores = score_questions(questions, rankings, k=2)

    assert scores[["retriever", "id", "wording", "recall", "rr"]].to_dict(
        "records"
    ) == [
        {
            "retriever": "bm25",
            "id": "rct01-lex",
            "wording": Wording.LEXICAL,
            "recall": 1.0,
            "rr": 1.0,
        },
        {
            "retriever": "bm25",
            "id": "rct01-user",
            "wording": Wording.PARAPHRASE,
            "recall": 1.0,
            "rr": 0.5,
        },
        {
            "retriever": "bge",
            "id": "rct01-lex",
            "wording": Wording.LEXICAL,
            "recall": 0.0,
            "rr": 0.0,
        },
        {
            "retriever": "bge",
            "id": "rct01-user",
            "wording": Wording.PARAPHRASE,
            "recall": 0.0,
            "rr": 0.0,
        },
    ]
    assert (scores["pair"] == "rct01").all()
    assert (scores["category"] == Category.SINGLE).all()


@pytest.mark.parametrize(
    ("values", "mean", "half_width"),
    [
        ([1.0, 0.0], 0.5, 1.96 * 0.5),
        ([2.0, 2.0, 2.0], 2.0, 0.0),
        ([0.7], 0.7, None),
    ],
    ids=["two-values", "no-spread", "single-value"],
)
def test_mean_ci(values: list[float], mean: float, half_width: float | None) -> None:
    result_mean, result_half_width = mean_ci(pd.Series(values))

    assert result_mean == pytest.approx(mean)
    if half_width is None:
        assert result_half_width is None
    else:
        assert result_half_width == pytest.approx(half_width)


def test_mean_ci_rejects_empty() -> None:
    with pytest.raises(ValueError):
        mean_ci(pd.Series([], dtype=float))


def test_summary_table(scores) -> None:
    table = summary_table(scores, Metric.RECALL, baseline="bm25")

    assert table["retriever"].tolist() == ["bm25", "bge", "bge − bm25"]
    assert table["n"].tolist() == [3, 3, 3]
    means = {
        row.retriever: {
            c: getattr(row, c)[0] for c in ("overall", "lexical", "paraphrase", "gain")
        }
        for row in table.itertuples()
    }
    assert means["bm25"] == pytest.approx(
        {"overall": 1 / 2, "lexical": 2 / 3, "paraphrase": 1 / 3, "gain": -1 / 3}
    )
    assert means["bge"] == pytest.approx(
        {"overall": 5 / 6, "lexical": 2 / 3, "paraphrase": 1.0, "gain": 1 / 3}
    )
    assert means["bge − bm25"] == pytest.approx(
        {"overall": 1 / 3, "lexical": 0.0, "paraphrase": 2 / 3, "gain": 2 / 3}
    )


def test_summary_table_rejects_unknown_baseline(scores) -> None:
    with pytest.raises(ValueError, match="bm52"):
        summary_table(scores, Metric.RECALL, baseline="bm52")


def test_format_table() -> None:
    table = pd.DataFrame(
        [
            {
                "retriever": "bm25",
                "n": 30,
                "overall": (0.5, 0.1234),
                "lexical": (1.0, None),
                "paraphrase": (-0.0001, 0.05),
                "gain": (-0.25, 0.1),
            },
        ]
    )

    formatted = format_table(table)

    assert formatted.to_dict("records") == [
        {
            "Retriever": "bm25",
            "Pairs": 30,
            "Overall": "0.50 ± 0.12",
            "Lexical": "1.00",
            "Paraphrase": "0.00 ± 0.05",
            "Paraphrase gain": "-0.25 ± 0.10",
        },
    ]
    assert table.loc[0, "overall"] == (0.5, 0.1234)


def test_summary_table_without_baseline_has_no_comparison_rows(scores) -> None:
    table = summary_table(scores, Metric.RECALL)

    assert table["retriever"].tolist() == ["bm25", "bge"]
    assert table.loc[1, "gain"][0] == pytest.approx(1 / 3)


def test_long_chunk_pairs_needs_all_relevant_chunks_long(make_pair: MakePair) -> None:
    questions = (
        make_pair("anx01", ("anxIII",))
        + make_pair("art01", ("art5", "art3"))
        + make_pair("rct01", ("rct1",))
    )
    token_counts = {"anxIII": 900, "art5": 700, "art3": 120, "rct1": 512}

    assert long_chunk_pairs(questions, token_counts, limit=512) == {"anx01"}
