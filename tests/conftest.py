from pathlib import Path

import pytest

from actqa.corpus import Chunk

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def article_chunk():
    """An article chunk with a title and text."""
    return Chunk(kind="article", text="Sample text", number="3", title="Sample title")


@pytest.fixture
def single_paragraph_article_with_table() -> str:
    """Article 7: text directly in the article (table included),
    no numbered paragraphs."""
    return (FIXTURES / "article_16.html").read_text(encoding="utf-8")


@pytest.fixture
def single_paragraph_article() -> str:
    """Article 4: text directly in the article, no numbered paragraphs."""
    return (FIXTURES / "article_4.html").read_text(encoding="utf-8")


@pytest.fixture
def multi_paragraph_article() -> str:
    """Article 7: three numbered paragraphs,
    with lettered points and nested sub-points."""
    return (FIXTURES / "article_7.html").read_text(encoding="utf-8")
