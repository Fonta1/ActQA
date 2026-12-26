import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from actqa.evaluation.gold import GoldQuestion, Wording
from actqa.retrieval import Retriever

_EXPECTED_KEYS_JUDGE = frozenset(
    {"pair", "questions", "labelled", "chunk", "text", "relevant"}
)

POOL_DEPTH = 5


@dataclass(frozen=True)
class Judgement:
    """One line of the judgements file: a pooled chunk judged for a pair.

    ``relevant`` is None until the chunk has been judged.
    """

    pair: str
    questions: list[str]
    labelled: tuple[str, ...]
    chunk: str
    text: str
    relevant: bool | None


def _parse_judgement(record: Any) -> Judgement:
    """Convert one decoded JSON line into a Judgement.

    Raises:
        ValueError: If the line is not a JSON object, its keys are not exactly
            the expected ones, or ``relevant`` is not true, false or null.
    """

    if not isinstance(record, dict):
        raise ValueError(f"expected a JSON object, got {type(record).__name__}")

    keys = set(record)
    if keys != _EXPECTED_KEYS_JUDGE:
        missing = sorted(_EXPECTED_KEYS_JUDGE - keys)
        unexpected = sorted(keys - _EXPECTED_KEYS_JUDGE)
        raise ValueError(f"missing keys {missing}, unexpected keys {unexpected}")

    relevant = record["relevant"]
    if not (relevant is None or isinstance(relevant, bool)):
        raise ValueError(f"relevant must be {[True, False, None]}, got {relevant}")

    return Judgement(
        pair=record["pair"],
        questions=record["questions"],
        labelled=tuple(record["labelled"]),
        chunk=record["chunk"],
        text=record["text"],
        relevant=relevant,
    )


def _check_and_filter_judgements(
    judgements: dict[str, list[tuple[str, bool | None]]],
) -> dict[str, set[str]]:
    """Keep the fully judged pairs and their chunks judged relevant.

    A pair is fully judged when none of its chunks is still unjudged. Fully
    judged pairs with no relevant chunk map to an empty set; pairs still being
    judged are left out.
    """
    filtered: dict[str, set[str]] = {}
    for pair, chunks in judgements.items():
        values = [c[1] for c in chunks]
        if None not in values:
            filtered[pair] = {chunk for chunk, rel in chunks if rel}
    return filtered


def load_new_labels(path: Path) -> dict[str, set[str]]:
    """Load the judgements file and return the labels ready to merge.

    Blank lines are skipped.

    Returns:
        For each fully judged pair, the chunk IDs judged relevant (possibly
        none). Pairs with unjudged chunks are not included.

    Raises:
        ValueError: If a line is malformed or a (pair, chunk) appears twice.
            The message names the file and line.
    """
    judgements: dict[str, list[tuple[str, bool | None]]] = defaultdict(
        list[tuple[str, bool]]
    )
    seen_judgements: set[tuple[str, str]] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                judgement = _parse_judgement(json.loads(line))
                if (judgement.pair, judgement.chunk) in seen_judgements:
                    raise ValueError(
                        f"duplicate judgement {judgement.pair, judgement.chunk}"
                    )
            except ValueError as e:
                raise ValueError(f"{path}:{line_number}: {e}") from e

            seen_judgements.add((judgement.pair, judgement.chunk))
            judgements[judgement.pair].append((judgement.chunk, judgement.relevant))

    return _check_and_filter_judgements(judgements)


def build_pools(
    questions: Sequence[GoldQuestion],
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


def load_pooled(path: Path) -> dict[str, set[str]]:
    """Return the chunks already in the judgements file, judged or not, by pair.

    A missing file means nothing has been pooled yet and gives an empty dict.
    """
    pooled: defaultdict[str, set[str]] = defaultdict(set)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    pooled[record["pair"]].add(record["chunk"])
    return dict(pooled)


def build_pool_records(
    pools: Mapping[str, list[str]],
    questions: Sequence[GoldQuestion],
    texts: Mapping[str, str],
) -> list[Judgement]:
    """Build one unjudged Judgement per pooled chunk, ready to write.

    Each record carries both questions of its pair (lexical first), the pair's
    current labels and the chunk's text, so it can be judged from the file
    alone.

    Args:
        pools: Chunk IDs to judge, by pair, as returned by build_pools.
        questions: The gold questions; every pair in pools must have both.
        texts: Chunk text by chunk ID.
    """
    pool_records: list[Judgement] = []
    by_pair: defaultdict[str, list[GoldQuestion]] = defaultdict(list)

    for question in questions:
        by_pair[question.pair].append(question)

    for pair, chunk_ids in pools.items():
        by_wording = {q.wording: q for q in by_pair[pair]}
        lexical = by_wording[Wording.LEXICAL]
        paraphrase = by_wording[Wording.PARAPHRASE]

        for chunk_id in chunk_ids:
            record = Judgement(
                pair=pair,
                questions=[lexical.question, paraphrase.question],
                labelled=lexical.relevant,
                chunk=chunk_id,
                text=texts[chunk_id],
                relevant=None,
            )
            pool_records.append(record)

    return pool_records


def append_judgements(path: Path, judgements: Sequence[Judgement]) -> None:
    """Append judgements to path as JSON Lines, one judgement per line.

    The file is created if it does not exist. If its last line lacks a final
    newline (as can happen after editing it by hand), one is added first, so
    the new lines never join the last existing one.
    """
    needs_newline = (
        path.exists()
        and path.stat().st_size > 0
        and not path.read_text(encoding="utf-8").endswith("\n")
    )
    with path.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        for judgement in judgements:
            f.write(json.dumps(asdict(judgement), ensure_ascii=False) + "\n")
