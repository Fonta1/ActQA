import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import MakePair

from actqa.gold import (
    Category,
    GoldQuestion,
    Source,
    Wording,
    add_labels,
    check_labels,
    load_gold,
    load_new_labels,
    save_gold,
)

GOLD_FILE = Path(__file__).parents[1] / "evaluation" / "gold.jsonl"

Record = dict[str, Any]
WriteGold = Callable[[list[Record]], Path]


def _pair(
    pair: str = "art01",
    source: str = "art",
    relevant: list[str] | None = None,
    category: str = "single",
) -> list[Record]:
    """Two lines of gold.jsonl: a valid lexical/paraphrase pair, as raw records.

    Each test changes one field to make the pair invalid in one specific way.
    """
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


def test_load_returns_typedmake_pair(write_gold: WriteGold) -> None:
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


def testmake_pair_are_frozen(write_gold: WriteGold) -> None:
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


# --- adding judged labels ------------------------------------------------


def test_add_labels_rejects_unknown_pair(make_pair: MakePair) -> None:
    questions = make_pair("rct01", ("rct1",))

    with pytest.raises(ValueError, match=r"unknown pairs: \['zzz99'\]"):
        add_labels(questions, {"zzz99": {"art5"}})


@pytest.mark.parametrize(
    ("existing", "new", "expected"),
    [
        (("rct1",), {"rct8"}, ("rct1", "rct8")),
        (("rct1", "rct8"), {"rct8"}, ("rct1", "rct8")),
        (("rct1",), {"rct1", "rct8"}, ("rct1", "rct8")),
        (
            ("rct1", "art1.par1"),
            {"rct8", "rct176"},
            ("rct1", "art1.par1", "rct176", "rct8"),
        ),
        (("rct1",), set(), ("rct1",)),
    ],
    ids=["new", "already-present", "mixed", "sorted-after-existing", "empty"],
)
def test_add_labels_updates_only_the_pair(
    make_pair: MakePair,
    existing: tuple[str, ...],
    new: set[str],
    expected: tuple[str, ...],
) -> None:
    other = make_pair("anx01", ("anxIII",))
    questions = make_pair("rct01", existing) + other

    updated = add_labels(questions, {"rct01": new})

    assert updated == make_pair("rct01", expected) + other


def test_add_labels_twice_changes_nothing(make_pair: MakePair) -> None:
    questions = make_pair("rct01", ("rct1",))
    labels = {"rct01": {"rct8", "rct176"}}

    once = add_labels(questions, labels)

    assert add_labels(once, labels) == once


# --- saving --------------------------------------------------------------


def test_save_then_load_round_trips(make_pair: MakePair, tmp_path: Path) -> None:
    questions = make_pair("rct01", ("rct1",)) + make_pair("anx01", ("anxIII",))
    path = tmp_path / "gold.jsonl"

    save_gold(questions, path)

    assert load_gold(path) == questions
    assert not (tmp_path / "gold.jsonl.tmp").exists()


def test_save_overwrites_existing_file(make_pair: MakePair, tmp_path: Path) -> None:
    path = tmp_path / "gold.jsonl"
    save_gold(make_pair("rct01", ("rct1",)), path)
    new = make_pair("rct01", ("rct1", "rct8"))

    save_gold(new, path)

    assert load_gold(path) == new


@pytest.mark.parametrize(
    "break_questions",
    [
        lambda qs: qs[:1],
        lambda qs: [replace(qs[0], relevant=()), qs[1]],
    ],
    ids=["missing-partner", "empty-relevant"],
)
def test_invalid_save_leaves_existing_file_untouched(
    make_pair: MakePair,
    tmp_path: Path,
    break_questions: Callable[[list[GoldQuestion]], list[GoldQuestion]],
) -> None:
    path = tmp_path / "gold.jsonl"
    questions = make_pair("rct01", ("rct1",))
    save_gold(questions, path)
    before = path.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        save_gold(break_questions(questions), path)

    assert path.read_text(encoding="utf-8") == before
    assert not (tmp_path / "gold.jsonl.tmp").exists()


# --- loading judged labels -----------------------------------------------


def _judgement(pair: str, chunk: str, relevant: bool | None) -> Record:
    """A valid line of the judgements file."""
    return {
        "pair": pair,
        "questions": [f"{pair} lex", f"{pair} user"],
        "labelled": ["rct1"],
        "chunk": chunk,
        "text": f"Text of {chunk}.",
        "relevant": relevant,
    }


def _write_lines(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_new_labels_keeps_only_fully_judged_pairs(tmp_path: Path) -> None:
    records = [
        _judgement("rct01", "rct8", True),
        _judgement("rct01", "rct6", False),
        _judgement("rct01", "rct176", True),
        _judgement("rct04", "rct157", False),
        _judgement("rct05", "art4", True),
        _judgement("rct05", "art5", None),
    ]
    path = _write_lines(tmp_path / "j.jsonl", [json.dumps(r) for r in records])

    assert load_new_labels(path) == {"rct01": {"rct8", "rct176"}, "rct04": set()}


def test_load_new_labels_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_new_labels(tmp_path / "missing.jsonl")


_REMOVE = object()  # marker: pass key=_REMOVE to _with to delete that key


def _with(**changes: Any) -> str:
    """A valid judgement line as JSON, with the given fields changed or removed."""
    record = _judgement("rct01", "rct8", True)
    for key, value in changes.items():
        if value is _REMOVE:
            del record[key]
        else:
            record[key] = value
    return json.dumps(record)


_VALID = json.dumps(_judgement("rct01", "rct6", False))


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        (["[1, 2]"], r":1: expected a JSON object, got list"),
        (["{oops"], r":1: "),
        ([_with(chunk=_REMOVE)], r":1: missing keys \['chunk'\]"),
        ([_with(note="close")], r":1: missing keys \[\], unexpected keys \['note'\]"),
        ([_with(relevant="yes")], r":1: relevant must be .* got yes"),
        ([_with(relevant=1)], r":1: relevant must be .* got 1"),
        ([_with(relevant=0)], r":1: relevant must be .* got 0"),
        ([_with(), _with(relevant=False)], r":2: duplicate judgement"),
        ([_VALID, "", _with(relevant="yes")], r":3: relevant must be"),
    ],
    ids=[
        "not-an-object",
        "broken-json",
        "missing-key",
        "extra-key",
        "relevant-string",
        "relevant-one",
        "relevant-zero",
        "duplicate",
        "after-blank-line",
    ],
)
def test_load_new_labels_rejects_bad_lines(
    tmp_path: Path, lines: list[str], match: str
) -> None:
    path = _write_lines(tmp_path / "j.jsonl", lines)

    with pytest.raises(ValueError, match=match):
        load_new_labels(path)
