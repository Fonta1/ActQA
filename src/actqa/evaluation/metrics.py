from collections.abc import Collection, Sequence

from actqa.evaluation.gold import Category


def recall_at_k(
    retrieved: Sequence[str], relevant: Collection[str], k: int, category: Category
) -> float:
    """Score how much of a question's answer appears in the top k results.

    For a single question any relevant chunk answers it, so the score is 1.0 if
    at least one is in the top k and 0.0 otherwise. For a multi question the
    chunks must be combined, so the score is the fraction of them found.

    Args:
        retrieved: Chunk IDs, best first. May be empty.
        relevant: The question's gold labels.
        k: How many of the top results to consider.
        category: Whether one chunk answers the question or several are needed.

    Raises:
        ValueError: If relevant is empty or k is not positive.
    """

    if not relevant:
        raise ValueError(
            f"Can't compute recall@k."
            f" No relevant chunks given for the question. Got {relevant}"
        )

    if k <= 0:
        raise ValueError(f"Recall@k needs a positive k. Got {k}")

    found = set(retrieved[:k]) & set(relevant)

    if category == Category.SINGLE:
        if len(found) > 0:
            return 1.0
        else:
            return 0.0
    else:
        return len(found) / len(set(relevant))


def reciprocal_rank(
    retrieved: Sequence[str], relevant: Collection[str], k: int
) -> float:
    """Return 1 / rank of the first relevant chunk in the top k, or 0.0 if none.

    Ranks start at 1. Averaged over questions, this gives MRR@k.

    Raises:
        ValueError: If relevant is empty or k is not positive.
    """

    if not relevant:
        raise ValueError(
            f"Can't compute RR@k."
            f" No relevant chunks given for the question. Got {relevant}"
        )

    if k <= 0:
        raise ValueError(f"RR@k needs a positive k. Got {k}")

    for rank, elem in enumerate(retrieved[:k], start=1):
        if elem in relevant:
            return 1 / rank
    return 0.0
