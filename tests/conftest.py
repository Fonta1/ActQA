import pytest

from actqa.corpus import Chunk


@pytest.fixture
def article_chunk():
    """An article chunk with a title and text."""
    return Chunk(kind="article", text="Sample text", number="3", title="Sample title")
