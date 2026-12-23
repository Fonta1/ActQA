import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any


class Wording(StrEnum):
    """Whose words a question uses."""

    LEXICAL = "lexical"
    PARAPHRASE = "paraphrase"


class Category(StrEnum):
    """Whether one chunk answers a question, or several must be combined."""

    SINGLE = "single"
    MULTI = "multi"


class Source(StrEnum):
    """The kind of text a question pair was written from."""

    RCT = "rct"
    ART = "art"
    ANX = "anx"


@dataclass(frozen=True)
class GoldQuestion:
    """One gold question with the chunks needed to answer it."""

    id: str
    pair: str
    wording: Wording
    question: str
    relevant: tuple[str, ...]
    category: Category
    source: Source


_EXPECTED_KEYS_JUDGE = frozenset(
    {"pair", "questions", "labelled", "chunk", "text", "relevant"}
)

_EXPECTED_KEYS_GOLD = frozenset(
    {"id", "pair", "wording", "question", "relevant", "category", "source"}
)
_ID_SUFFIX = {Wording.LEXICAL: "lex", Wording.PARAPHRASE: "user"}
_SHARED_WITHIN_PAIR = ("relevant", "category", "source")


def _parse_record(record: Any) -> GoldQuestion:
    """Convert one decoded JSON line into a GoldQuestion.

    Raises:
        ValueError: If keys are missing or unexpected, a field has the wrong
            type, or an enum field has a value outside its allowed set.
    """
    if not isinstance(record, dict):
        raise ValueError(f"expected a JSON object, got {type(record).__name__}")

    keys = set(record)
    if keys != _EXPECTED_KEYS_GOLD:
        missing = sorted(_EXPECTED_KEYS_GOLD - keys)
        unexpected = sorted(keys - _EXPECTED_KEYS_GOLD)
        raise ValueError(f"missing keys {missing}, unexpected keys {unexpected}")

    question = record["question"]
    if not isinstance(question, str):
        raise ValueError("question must be a string")

    relevant = record["relevant"]
    if not isinstance(relevant, list) or not all(
        isinstance(label, str) for label in relevant
    ):
        raise ValueError("relevant must be a list of chunk IDs")

    return GoldQuestion(
        id=record["id"],
        pair=record["pair"],
        wording=Wording(record["wording"]),
        question=question.strip(),
        relevant=tuple(relevant),
        category=Category(record["category"]),
        source=Source(record["source"]),
    )


def _check_question(gold: GoldQuestion) -> None:
    """Check the rules that apply to a single question."""
    expected_id = f"{gold.pair}-{_ID_SUFFIX[gold.wording]}"
    if gold.id != expected_id:
        raise ValueError(
            f"id {gold.id!r} does not match pair and wording: expected {expected_id!r}"
        )

    if not gold.pair.startswith(gold.source):
        raise ValueError(f"pair {gold.pair!r} does not match source '{gold.source}'")

    if not gold.question:
        raise ValueError("question is empty")

    if not gold.relevant:
        raise ValueError("relevant is empty")

    if len(gold.relevant) != len(set(gold.relevant)):
        raise ValueError(f"relevant contains duplicates: {list(gold.relevant)}")


def _check_pairs(pairs: dict[str, list[tuple[int, GoldQuestion]]]) -> None:
    """Check that each pair has one entry per wording and shared fields agree.

    Raises:
        ValueError: On the first pair that breaks a rule, naming its lines.
    """
    for pair, entries in pairs.items():
        lines = [line_number for line_number, _ in entries]
        questions = [gold for _, gold in entries]

        wordings = sorted(gold.wording for gold in questions)
        if wordings != sorted(Wording):
            raise ValueError(
                f"pair {pair!r} (lines {lines}) must have one lexical and one"
                f" paraphrase entry, got {[str(w) for w in wordings]}"
            )

        first, second = questions
        for field in _SHARED_WITHIN_PAIR:
            if getattr(first, field) != getattr(second, field):
                raise ValueError(
                    f"pair {pair!r} (lines {lines}) differs in {field!r}:"
                    f" {getattr(first, field)} vs {getattr(second, field)}"
                )


def load_gold(path: Path) -> list[GoldQuestion]:
    """Load the gold questions from a JSON Lines file and validate them.

    Blank lines are skipped. Surrounding whitespace is stripped from questions.

    Raises:
        ValueError: If any line or pair breaks the gold-set rules. The message
            names the file and the line(s) involved.
    """
    questions: list[GoldQuestion] = []
    seen_ids: set[str] = set()
    pairs: defaultdict[str, list[tuple[int, GoldQuestion]]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                gold = _parse_record(json.loads(line))
                _check_question(gold)
                if gold.id in seen_ids:
                    raise ValueError(f"duplicate id {gold.id!r}")
            except ValueError as e:
                raise ValueError(f"{path}:{line_number}: {e}") from e

            seen_ids.add(gold.id)
            pairs[gold.pair].append((line_number, gold))
            questions.append(gold)

    try:
        _check_pairs(pairs)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e

    return questions


def check_labels(questions: Sequence[GoldQuestion], chunk_ids: Iterable[str]) -> None:
    """Check that every relevant label is the ID of an existing chunk.

    Raises:
        ValueError: Listing every unknown label and the questions using it.
    """
    known = set(chunk_ids)
    unknown = {
        gold.id: [label for label in gold.relevant if label not in known]
        for gold in questions
    }
    unknown = {qid: labels for qid, labels in unknown.items() if labels}
    if unknown:
        raise ValueError(f"unknown chunk IDs in gold labels: {unknown}")


def add_labels(
    questions: Sequence[GoldQuestion], new_labels: Mapping[str, set[str]]
) -> list[GoldQuestion]:
    """Return the questions with each pair's new labels appended to relevant.

    Labels already present are not added again, so applying the same labels
    twice changes nothing. New labels are appended in sorted order after the
    existing ones, whose order is kept.

    Raises:
        ValueError: If ``new_labels`` names a pair that no question has.
    """
    unknown = set(new_labels) - {q.pair for q in questions}
    if unknown:
        raise ValueError(f"labels for unknown pairs: {sorted(unknown)}")

    updated: list[GoldQuestion] = []
    for q in questions:
        added = new_labels.get(q.pair, set()) - set(q.relevant)
        if added:
            q = replace(q, relevant=q.relevant + tuple(sorted(added)))
        updated.append(q)
    return updated


def save_gold(questions: Sequence[GoldQuestion], path: Path) -> None:
    """Write the questions to path as JSON Lines, one question per line.

    The questions are written to a temporary file next to path and loaded back
    with load_gold; path is replaced only if that succeeds, so it never holds
    an invalid gold set.

    Raises:
        ValueError: If the questions break a gold-set rule. Path is unchanged.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")

    try:
        load_gold(tmp_path)  # raises if the written file breaks any gold-set rule
    except ValueError:
        tmp_path.unlink()
        raise

    tmp_path.replace(path)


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
        labelled=record["labelled"],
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
