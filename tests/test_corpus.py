from dataclasses import FrozenInstanceError

import pytest

from actqa.corpus import Chunk, parse_articles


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


def test_single_paragraph_article_gives_one_chunk(single_paragraph_article):
    expected_text = (
        "Providers and deployers of AI systems shall take measures to ensure, "
        "to their best extent, a sufficient level of AI literacy of their staff"
        " and other persons dealing with the operation and use of AI systems on"
        " their behalf, taking into account their technical knowledge, experience,"
        " education and training and the context the AI systems are to be used in,"
        " and considering the persons or groups of persons on whom the AI systems"
        " are to be used."
    )

    chunks = parse_articles(single_paragraph_article)

    assert len(chunks) == 1
    assert chunks[0].title == "AI literacy"
    assert chunks[0].id == "art4"
    assert chunks[0].paragraph is None
    assert chunks[0].text == expected_text


def test_article_without_numbered_paragraphs_includes_its_points(single_paragraph_article_with_table):
    expected_starting_text = (
        "Providers of high-risk AI systems shall:"
        " (a) ensure that their high-risk AI systems are compliant"
        " with the requirements set out in Section 2;"
    )

    chunks = parse_articles(single_paragraph_article_with_table)

    assert len(chunks) == 1
    assert chunks[0].title == "Obligations of providers of high-risk AI systems"
    assert chunks[0].id == "art16"
    assert chunks[0].paragraph is None
    assert chunks[0].text.startswith(expected_starting_text)


def test_multi_paragraph_article_gives_one_chunk_per_paragraph(multi_paragraph_article):

    chunks = parse_articles(multi_paragraph_article)

    assert len(chunks) == 3

    assert [chunk.id for chunk in chunks] == ["art7.par1", "art7.par2", "art7.par3"]
    assert all(chunk.title == "Amendments to Annex III" for chunk in chunks)


def test_article_text_is_normalised(multi_paragraph_article):
    chunks = parse_articles(multi_paragraph_article)

    for chunk in chunks:
        assert "\xa0" not in chunk.text
        assert "  " not in chunk.text
        assert chunk.text == chunk.text.strip()


def test_paragraph_keeps_its_number_and_points(multi_paragraph_article):
    paragraph_2 = parse_articles(multi_paragraph_article)[1]

    assert paragraph_2.text.startswith(
        "2. When assessing the condition under paragraph 1, point (b), the Commission"
    )
    assert (
        "(k) the extent to which existing Union law provides for: "
        "(i) effective measures of redress" in paragraph_2.text
    )


def test_article_text_excludes_heading_and_title(single_paragraph_article):
    (chunk,) = parse_articles(single_paragraph_article)

    assert chunk.text.startswith(
        "Providers and deployers of AI systems shall take measures"
    )
