"""Build judging pools for the gold set from the top results of several retrievers."""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from actqa.gold import GoldQuestion
from actqa.retrieval import Retriever


def build_pools(
    questions: Iterable[GoldQuestion],
    retrievers: Mapping[str, Retriever],
    k: int = 10,
    pooled: Mapping[str, set[str]] | None = None,
) -> dict[str, list[str]]:
    """Collect, for each pair, the chunks still to be judged.

    A pair's pool is the union of the top ``k`` results of every retriever for
    both of its wordings, minus the chunks already labelled relevant and the
    chunks already pooled for that pair.

    Args:
        questions: The gold questions; both wordings of a pair share one pool.
        retrievers: Retrievers to pool from, by name.
        k: How many results to take from each retriever per question.
        pooled: Chunk IDs already in the judgements file, judged or not, by
            pair. Defaults to none.

    Returns:
        For each pair, the chunk IDs to judge, sorted by ID so that the order
        reveals neither the retriever nor the rank.

    Raises:
        ValueError: If ``k`` is not positive or no retrievers are given.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not retrievers:
        raise ValueError("at least one retriever is required")
    pooled = pooled or {}

    candidates: defaultdict[str, set[str]] = defaultdict(set)
    known: defaultdict[str, set[str]] = defaultdict(set)

    by_pair: defaultdict[str, list[GoldQuestion]] = defaultdict(list)
    for question in questions:
        by_pair[question.pair].append(question)

    pools: dict[str, list[str]] = {}
    for pair, pair_questions in by_pair.items():
        known = {label for q in pair_questions for label in q.relevant}
        known |= pooled.get(pair, set())
        candidates: set[str] = set()
        for question in pair_questions:
            for retriever in retrievers.values():
                results = retriever.search(question.question, k=k)
                candidates.update(chunk_id for chunk_id, _ in results)
        pools[pair] = sorted(candidates - known)
    return pools
