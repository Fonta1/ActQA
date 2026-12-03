from dataclasses import FrozenInstanceError

import pytest

from actqa.corpus import Chunk


@pytest.mark.parametrize(
    ("kind", "paragraph", "number", "expected_id"),
    [
        ("recital", None, "2", "rct2"),
        ("article", 1, "7", "art7.par1"),
        ("annex", None, "VII", "anxVII"),
    ],
    ids=["recital", "article", "annex"],
)
def test_id_creation(kind, paragraph, number, expected_id):
    chunk = Chunk(
        kind=kind,
        text="Sample text",
        number=number,
        paragraph=paragraph,
        title="Sample title",
    )

    assert chunk.id == expected_id


def test_frozen_chunk_raises_error(article_chunk):
    with pytest.raises(FrozenInstanceError):
        article_chunk.title = "New sample title"
