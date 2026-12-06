import json

import pytest

from actqa.corpus import Chunk
from actqa.dataset import load_chunks, save_chunks

CHUNKS = [
    Chunk(kind="recital", number="1", text="(1) The purpose of this Regulation…"),
    Chunk(
        kind="article",
        number="7",
        paragraph=2,
        title="Amendments to Annex III",
        text="2. When assessing…",
    ),
    Chunk(
        kind="article",
        number="3",
        point=4,
        title="Definitions",
        text="For the purposes…: (4) ‘deployer’ means…",
    ),
    Chunk(
        kind="annex",
        number="XI",
        title="Technical documentation…",
        text="Section 1 Information…",
    ),
]


def test_chunks_survive_a_save_and_load_round_trip(tmp_path):
    path = tmp_path / "chunks.jsonl"

    save_chunks(CHUNKS, path)

    assert load_chunks(path) == CHUNKS


def test_load_rejects_a_stored_id_that_does_not_match_the_fields(tmp_path):
    record = {
        "id": "art9",
        "kind": "article",
        "number": "3",
        "point": 4,
        "paragraph": None,
        "title": "Definitions",
        "text": "(4) ‘deployer’ means …",
    }
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_chunks(path)
