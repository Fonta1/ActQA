from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from actqa.evaluation.gold import GoldQuestion
from actqa.evaluation.metrics import recall_at_k, reciprocal_rank

_SUMMARY_COLUMNS = ("overall", "lexical", "paraphrase", "gain")
_HEADERS = {
    "retriever": "Retriever",
    "n": "Pairs",
    "overall": "Overall",
    "lexical": "Lexical",
    "paraphrase": "Paraphrase",
    "gain": "Paraphrase gain",
}


class Metric(StrEnum):
    RECALL = "recall"
    RR = "rr"


METRIC_NAMES = {Metric.RECALL: "Recall", Metric.RR: "MRR"}


def score_questions(
    questions: Sequence[GoldQuestion],
    rankings: Mapping[str, Mapping[str, list[str]]],
    k: int,
) -> pd.DataFrame:
    """Score every question for every retriever.

    Args:
        questions: The gold questions.
        rankings: For each retriever, the ranked chunk IDs per question ID.
        k: How many top results each metric considers.

    Returns:
        One row per retriever and question, with its pair, wording, category,
        Recall@k ("recall") and reciprocal rank at k ("rr").
    """

    rows: list[dict[str, Any]] = []
    for retriever, by_question in rankings.items():
        for q in questions:
            rk = recall_at_k(by_question[q.id], q.relevant, k, q.category)
            rr = reciprocal_rank(by_question[q.id], q.relevant, k)
            rows.append(
                {
                    "retriever": retriever,
                    "id": q.id,
                    "pair": q.pair,
                    "wording": q.wording,
                    "category": q.category,
                    "recall": rk,
                    "rr": rr,
                }
            )
    return pd.DataFrame(rows)


def mean_ci(values: pd.Series) -> tuple[float, float | None]:
    """Return the mean and the half-width of its 95% confidence interval.

    The half-width is 1.96 standard errors (normal approximation). With a single
    value there is no interval, and it is None.

    Raises:
        ValueError: If values is empty.
    """

    if len(values) == 0:
        raise ValueError("mean and std cannot be calculated on an empty list")

    mean = float(np.mean(values))

    if len(values) == 1:
        return (mean, None)

    return (mean, float(1.96 * (np.std(values, ddof=1) / np.sqrt(len(values)))))


def _summary_row(label: str, pairs: pd.DataFrame) -> dict[str, Any]:
    """Summarise per-pair values as one table row.

    The row holds the retriever label, n, and a (mean, half-width) per column.
    """

    return {"retriever": label, "n": len(pairs)} | {
        column: mean_ci(pairs[column])
        for column in ("overall", "lexical", "paraphrase", "gain")
    }


def summary_table(
    scores: pd.DataFrame, metric: Metric, baseline: str | None = None
) -> pd.DataFrame:
    """Build the results table for one metric, with paired comparisons.

    Each pair's two wordings are lined up, so that every interval comes from
    per-pair values: pair averages for overall, paraphrase minus lexical for the
    gain, and each retriever minus the baseline, pair by pair, for the comparison
    rows.

    Args:
        scores: Per-question scores, as returned by score_questions.
        metric: The score column to summarise, "recall" or "rr".
        baseline: The retriever every other one is compared with, or None
        for no comparison rows.

    Returns:
        One row per retriever, then, with a baseline, one
        "<retriever> − <baseline>" row per other retriever. Each has n (the
        number of pairs) and, for overall, lexical, paraphrase and gain, a
        (mean, half-width) tuple.

    Raises:
        ValueError: If baseline is not among the retrievers in scores.
    """

    retrievers = scores["retriever"].unique()

    if baseline is not None and baseline not in retrievers:
        raise ValueError(
            f"baseline {baseline!r} is not among the evaluated retrievers:"
            f" {sorted(retrievers)}"
        )

    by_pair = scores.pivot(
        index=["retriever", "pair"], columns="wording", values=metric
    )
    by_pair["overall"] = (by_pair["lexical"] + by_pair["paraphrase"]) / 2
    by_pair["gain"] = by_pair["paraphrase"] - by_pair["lexical"]

    results: list[dict[str, Any]] = []

    for retriever in retrievers:
        results.append(_summary_row(retriever, by_pair.loc[retriever]))

    if baseline is not None:
        for retriever in [r for r in retrievers if r != baseline]:
            difference = by_pair.loc[retriever] - by_pair.loc[baseline]
            results.append(_summary_row(f"{retriever} − {baseline}", difference))

    return pd.DataFrame(results)


def _format_cell(cell: tuple[float, float | None]) -> str:
    """Format a (mean, half-width) cell as "0.50 ± 0.12", or "0.50" with no interval."""
    mean, half_width = cell
    if half_width is None:
        return f"{mean:z.2f}"
    return f"{mean:z.2f} ± {half_width:.2f}"


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a summary table with readable cells and column headers."""
    formatted = table.copy()
    for column in _SUMMARY_COLUMNS:
        formatted[column] = formatted[column].map(_format_cell)
    return formatted.rename(columns=_HEADERS)


def long_chunk_pairs(
    questions: Sequence[GoldQuestion],
    token_counts: Mapping[str, int],
    limit: int,
) -> set[str]:
    """Return the pairs whose answer lies only in chunks longer than limit tokens.

    A pair is long-chunk when every one of its relevant chunks exceeds the limit:
    then truncation at the limit leaves no short chunk that answers it.

    Args:
        questions: The gold questions.
        token_counts: Token count of every chunk, by chunk ID.
        limit: The encoder's maximum input length, in tokens.

    Raises:
        KeyError: If a relevant chunk has no token count.
    """
    return {
        q.pair
        for q in questions
        if all(token_counts[label] > limit for label in q.relevant)
    }
