import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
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


_EXPECTED_KEYS = frozenset(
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
    if keys != _EXPECTED_KEYS:
        missing = sorted(_EXPECTED_KEYS - keys)
        unexpected = sorted(keys - _EXPECTED_KEYS)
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


def check_labels(questions: Iterable[GoldQuestion], chunk_ids: Iterable[str]) -> None:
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
