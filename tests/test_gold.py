import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from actqa.gold import Category, GoldQuestion, Source, Wording, check_labels, load_gold

GOLD_FILE = Path(__file__).parents[1] / "evaluation" / "gold.jsonl"

Record = dict[str, Any]
WriteGold = Callable[[list[Record]], Path]


def _pair(
    pair: str = "art01",
    source: str = "art",
    relevant: list[str] | None = None,
    category: str = "single",
) -> list[Record]:
    """A valid lexical/paraphrase pair of records."""
    relevant = relevant if relevant is not None else ["art3.pt4"]
    common = {
        "pair": pair,
        "relevant": relevant,
        "category": category,
        "source": source,
    }
    return [
        {
            "id": f"{pair}-lex",
            "wording": "lexical",
            "question": "Who is a deployer?",
            **common,
        },
        {
            "id": f"{pair}-user",
            "wording": "paraphrase",
            "question": "Who counts as someone using an AI system?",
            **common,
        },
    ]


@pytest.fixture
def write_gold(tmp_path: Path) -> WriteGold:
    """Write records as JSON Lines and return the file path."""

    def write(records: list[Record]) -> Path:
        path = tmp_path / "gold.jsonl"
        lines = [json.dumps(record) for record in records]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    return write


# --- valid input ---------------------------------------------------------


def test_load_returns_typed_questions(write_gold: WriteGold) -> None:
    questions = load_gold(write_gold(_pair()))

    assert questions[0] == GoldQuestion(
        id="art01-lex",
        pair="art01",
        wording=Wording.LEXICAL,
        question="Who is a deployer?",
        relevant=("art3.pt4",),
        category=Category.SINGLE,
        source=Source.ART,
    )
    assert [q.id for q in questions] == ["art01-lex", "art01-user"]


def test_load_strips_question(write_gold: WriteGold) -> None:
    records = _pair()
    records[0]["question"] = "  Who is a deployer?\n"

    assert load_gold(write_gold(records))[0].question == "Who is a deployer?"


def test_pair_order_in_file_does_not_matter(write_gold: WriteGold) -> None:
    lexical, paraphrase = _pair()

    assert len(load_gold(write_gold([paraphrase, lexical]))) == 2


def test_blank_lines_are_skipped_and_line_numbers_stay_real(tmp_path: Path) -> None:
    lexical, paraphrase = _pair()
    paraphrase["relevant"] = []
    path = tmp_path / "gold.jsonl"
    path.write_text(
        f"{json.dumps(lexical)}\n\n{json.dumps(paraphrase)}\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"gold\.jsonl:3: relevant is empty"):
        load_gold(path)


def test_questions_are_frozen(write_gold: WriteGold) -> None:
    question = load_gold(write_gold(_pair()))[0]

    with pytest.raises(AttributeError):
        question.question = "changed"  # type: ignore[misc]


# --- invalid lines -------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"wording": "lexcial"}, "not a valid Wording"),
        ({"category": "several"}, "not a valid Category"),
        ({"source": "rec"}, "not a valid Source"),
        ({"wordng": "lexical"}, r"unexpected keys \['wordng'\]"),
        ({"question": 42}, "question must be a string"),
        ({"question": "   "}, "question is empty"),
        ({"relevant": "art3"}, "relevant must be a list"),
        ({"relevant": ["art3", 3]}, "relevant must be a list"),
        ({"relevant": []}, "relevant is empty"),
        ({"relevant": ["art3", "art3"]}, "relevant contains duplicates"),
        ({"id": "art01-user"}, "expected 'art01-lex'"),
        ({"source": "rct"}, "does not match source 'rct'"),
    ],
)
def test_invalid_line_names_the_line(
    write_gold: WriteGold, changes: Record, match: str
) -> None:
    records = _pair()
    records[0].update(changes)

    with pytest.raises(ValueError, match=match) as exc_info:
        load_gold(write_gold(records))

    assert ":1: " in str(exc_info.value)


def test_missing_key(write_gold: WriteGold) -> None:
    records = _pair()
    del records[1]["category"]

    with pytest.raises(ValueError, match=r":2: missing keys \['category'\]"):
        load_gold(write_gold(records))


@pytest.mark.parametrize("line", ["{oops", "[1, 2]"])
def test_malformed_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text(line + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=":1: "):
        load_gold(path)


def test_original_error_is_chained(write_gold: WriteGold) -> None:
    records = _pair()
    records[0]["wording"] = "lexcial"

    with pytest.raises(ValueError) as exc_info:
        load_gold(write_gold(records))

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_duplicate_id(write_gold: WriteGold) -> None:
    records = _pair()
    records.append(records[0])

    with pytest.raises(ValueError, match=":3: duplicate id 'art01-lex'"):
        load_gold(write_gold(records))


# --- invalid pairs -------------------------------------------------------


def test_missing_partner(write_gold: WriteGold) -> None:
    with pytest.raises(ValueError, match=r"pair 'art01' \(lines \[1\]\)"):
        load_gold(write_gold(_pair()[:1]))


def test_two_lexical_entries_in_one_pair(write_gold: WriteGold) -> None:
    lexical, _ = _pair()
    second = {**lexical, "question": "Another question?"}

    with pytest.raises(ValueError, match=":2: duplicate id 'art01-lex'"):
        load_gold(write_gold([lexical, second]))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("relevant", ["art4"], r"lines \[1, 2\]\) differs in 'relevant'"),
        ("category", "multi", r"lines \[1, 2\]\) differs in 'category'"),
        # A different source breaks the per-line pair/source rule first.
        ("source", "rct", ":2: pair 'art01' does not match source 'rct'"),
    ],
)
def test_pair_entries_must_agree(
    write_gold: WriteGold, field: str, value: Any, match: str
) -> None:
    records = _pair()
    records[1][field] = value

    with pytest.raises(ValueError, match=match):
        load_gold(write_gold(records))


def test_pairs_are_checked_independently(write_gold: WriteGold) -> None:
    records = _pair("art01") + _pair("anx01", source="anx", relevant=["anxIII"])

    assert len(load_gold(write_gold(records))) == 4


# --- labels against the corpus ------------------------------------------


def test_check_labels_accepts_known_ids(write_gold: WriteGold) -> None:
    questions = load_gold(write_gold(_pair()))

    check_labels(questions, ["art3.pt4", "art4"])


def test_check_labels_lists_every_unknown_label(write_gold: WriteGold) -> None:
    records = _pair(relevant=["art3.pt4", "art99", "anxXX"])
    questions = load_gold(write_gold(records))

    with pytest.raises(ValueError) as exc_info:
        check_labels(questions, ["art3.pt4"])

    message = str(exc_info.value)
    assert "art99" in message
    assert "anxXX" in message
    assert "art01-user" in message


# --- the real gold set ---------------------------------------------------


def test_real_gold_set_is_valid() -> None:
    questions = load_gold(GOLD_FILE)

    assert len(questions) == 60
    assert len({q.pair for q in questions}) == 30
