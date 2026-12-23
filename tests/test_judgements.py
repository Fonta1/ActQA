import json
from pathlib import Path
from typing import Any

import pytest
from conftest import MakePair

from actqa.evaluation.gold import GoldQuestion
from actqa.evaluation.judgements import (
    Judgement,
    append_judgements,
    build_pool_records,
    build_pools,
    load_new_labels,
    load_pooled,
)

Record = dict[str, Any]


class FakeRetriever:
    """Returns fixed results per query and records every call."""

    def __init__(self, results: dict[str, list[str]]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        self.calls.append((query, k))
        return [(chunk_id, 1.0) for chunk_id in self.results.get(query, [])[:k]]


@pytest.fixture
def questions(make_pair: MakePair) -> list[GoldQuestion]:
    return make_pair("art01", ("art3",)) + make_pair("anx01", ("anxIII",))


def test_pool_is_union_over_retrievers_and_wordings(
    questions: list[GoldQuestion],
) -> None:
    bm25 = FakeRetriever({"art01 lex": ["art5", "art3"], "art01 user": ["art26"]})
    dense = FakeRetriever({"art01 lex": ["art5"], "art01 user": ["art4"]})

    pools = build_pools(questions, {"bm25": bm25, "dense": dense})

    # art3 is already labelled; art5 is found twice but listed once.
    assert pools["art01"] == ["art26", "art4", "art5"]


def test_pools_are_kept_per_pair(questions: list[GoldQuestion]) -> None:
    retriever = FakeRetriever({"art01 lex": ["art5"], "anx01 lex": ["anxIV"]})

    pools = build_pools(questions, {"bm25": retriever})

    assert pools == {"art01": ["art5"], "anx01": ["anxIV"]}


def test_pooled_chunks_are_excluded_only_for_their_pair(
    questions: list[GoldQuestion],
) -> None:
    retriever = FakeRetriever({"art01 lex": ["art5", "art6"], "anx01 lex": ["art5"]})

    pools = build_pools(questions, {"bm25": retriever}, pooled={"art01": {"art5"}})

    assert pools == {"art01": ["art6"], "anx01": ["art5"]}


def test_pair_with_nothing_new_has_an_empty_pool(
    questions: list[GoldQuestion],
) -> None:
    retriever = FakeRetriever({"art01 lex": ["art3"]})

    pools = build_pools(questions, {"bm25": retriever})

    assert pools["art01"] == []


def test_every_question_is_searched_once_per_retriever_with_k(
    questions: list[GoldQuestion],
) -> None:
    bm25 = FakeRetriever({})
    dense = FakeRetriever({})

    build_pools(questions, {"bm25": bm25, "dense": dense}, k=5)

    expected = [(q.question, 5) for q in questions]
    assert bm25.calls == expected
    assert dense.calls == expected


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(questions: list[GoldQuestion], k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        build_pools(questions, {"bm25": FakeRetriever({})}, k=k)


def test_no_retrievers(questions: list[GoldQuestion]) -> None:
    with pytest.raises(ValueError, match="at least one retriever"):
        build_pools(questions, {})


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


# --- pooled chunks already in the file -----------------------------------


def test_load_pooled_groups_chunks_by_pair(tmp_path: Path) -> None:
    records = [
        _judgement("rct01", "rct8", True),
        _judgement("rct01", "rct6", None),
        _judgement("anx01", "anxIV", False),
    ]
    path = _write_lines(tmp_path / "j.jsonl", [json.dumps(r) for r in records])

    assert load_pooled(path) == {"rct01": {"rct8", "rct6"}, "anx01": {"anxIV"}}


def test_load_pooled_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_pooled(tmp_path / "missing.jsonl") == {}


# --- building and appending pool records ---------------------------------


def test_build_pool_records(make_pair: MakePair) -> None:
    questions = make_pair("rct01", ("rct1",)) + make_pair("anx01", ("anxIII",))
    texts = {"rct6": "Text six.", "rct8": "Text eight.", "anxIV": "Annex four."}
    pools = {"rct01": ["rct6", "rct8"], "anx01": ["anxIV"]}

    records = build_pool_records(pools, list(reversed(questions)), texts)

    assert records == [
        Judgement(
            pair="rct01",
            questions=["rct01 lex", "rct01 user"],
            labelled=("rct1",),
            chunk="rct6",
            text="Text six.",
            relevant=None,
        ),
        Judgement(
            pair="rct01",
            questions=["rct01 lex", "rct01 user"],
            labelled=("rct1",),
            chunk="rct8",
            text="Text eight.",
            relevant=None,
        ),
        Judgement(
            pair="anx01",
            questions=["anx01 lex", "anx01 user"],
            labelled=("anxIII",),
            chunk="anxIV",
            text="Annex four.",
            relevant=None,
        ),
    ]


def _record(chunk: str) -> Judgement:
    "Returns a well formatted Judgement object"
    return Judgement(
        pair="rct01",
        questions=["q lex", "q user"],
        labelled=("rct1",),
        chunk=chunk,
        text="‘quoted’ text",
        relevant=None,
    )


def test_append_creates_the_file(tmp_path: Path) -> None:
    path = tmp_path / "j.jsonl"

    append_judgements(path, [_record("rct6"), _record("rct8")])

    assert load_pooled(path) == {"rct01": {"rct6", "rct8"}}
    assert "‘quoted’" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("final_newline", [True, False], ids=["newline", "no-newline"])
def test_append_keeps_existing_lines(tmp_path: Path, final_newline: bool) -> None:
    path = tmp_path / "j.jsonl"
    existing = json.dumps(_judgement("rct01", "rct6", False))
    path.write_text(existing + ("\n" if final_newline else ""), encoding="utf-8")

    append_judgements(path, [_record("rct8")])

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == existing
    assert [json.loads(line)["chunk"] for line in lines] == ["rct6", "rct8"]
