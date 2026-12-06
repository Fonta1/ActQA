from dataclasses import FrozenInstanceError

import pytest

from actqa.corpus import Chunk, parse_act, parse_annexes, parse_articles, parse_recitals


@pytest.mark.parametrize(
    ("kind", "paragraph", "number", "point", "expected_id"),
    [
        ("recital", None, "2", None, "rct2"),
        ("article", 1, "7", None, "art7.par1"),
        ("annex", None, "VII", None, "anxVII"),
        ("article", None, "3", 4, "art3.pt4"),
    ],
    ids=["recital", "article", "annex", "definition"],
)
def test_id_creation(kind, paragraph, number, point, expected_id):
    chunk = Chunk(
        kind=kind,
        text="Sample text",
        number=number,
        paragraph=paragraph,
        title="Sample title",
        point=point,
    )

    assert chunk.id == expected_id


def test_frozen_chunk_raises_error(article_chunk):
    with pytest.raises(FrozenInstanceError):
        article_chunk.title = "New sample title"


def test_annex_without_sections_gives_one_chunk(annex6):
    expected_text = "1. The conformity assessment procedure based on internal control"

    expected_title = "Conformity assessment procedure based on internal control"

    chunks = parse_annexes(annex6)

    assert len(chunks) == 1
    assert chunks[0].title == expected_title
    assert chunks[0].id == "anxVI"
    assert chunks[0].paragraph is None
    assert chunks[0].text.startswith(expected_text)


def test_annex_with_sections_keeps_section_headings(annex11):
    expected_text = (
        "Section 1 Information to be provided by"
        " all providers of general-purpose AI models"
    )

    expected_title = (
        "Technical documentation referred to"
        " in Article 53(1), point (a) — technical"
        " documentation for providers of"
        " general-purpose AI models"
    )

    chunks = parse_annexes(annex11)

    assert len(chunks) == 1
    assert chunks[0].title == expected_title
    assert chunks[0].id == "anxXI"
    assert chunks[0].paragraph is None
    assert chunks[0].text.startswith(expected_text)
    assert "red teaming" in chunks[0].text
    assert "Section 2 Additional information" in chunks[0].text


def test_recital_gives_one_chunk_with_full_text(recital):
    expected_text = (
        "(1) The purpose of this Regulation is to improve the functioning of"
        " the internal market by laying down a uniform legal framework"
        " in particular for the development, the placing on the market,"
        " the putting into service and the use of artificial intelligence systems"
        " (AI systems) in the Union, in accordance with Union values, to promote"
        " the uptake of human centric and trustworthy artificial intelligence (AI)"
        " while ensuring a high level of protection of health, safety, fundamental"
        " rights as enshrined in the Charter of"
        " Fundamental Rights of the European Union"
        " (the ‘Charter’), including democracy, the rule of law and environmental"
        " protection, to protect against the harmful effects of AI systems"
        " in the Union, and to support innovation. This Regulation ensures"
        " the free movement, cross-border, of AI-based goods and services,"
        " thus preventing Member States from imposing restrictions on the development,"
        " marketing and use of AI systems, unless explicitly authorised"
        " by this Regulation."
    )

    chunks = parse_recitals(recital)

    assert len(chunks) == 1
    assert chunks[0].title is None
    assert chunks[0].id == "rct1"
    assert chunks[0].paragraph is None
    assert chunks[0].text == expected_text


def test_plain_article_gives_one_chunk_with_full_text(article4):
    expected_text = (
        "Providers and deployers of AI systems shall take measures to ensure, "
        "to their best extent, a sufficient level of AI literacy of their staff"
        " and other persons dealing with the operation and use of AI systems on"
        " their behalf, taking into account their technical knowledge, experience,"
        " education and training and the context the AI systems are to be used in,"
        " and considering the persons or groups of persons on whom the AI systems"
        " are to be used."
    )

    chunks = parse_articles(article4)

    assert len(chunks) == 1
    assert chunks[0].title == "AI literacy"
    assert chunks[0].id == "art4"
    assert chunks[0].paragraph is None
    assert chunks[0].text == expected_text


def test_article_without_numbered_paragraphs_includes_its_points(article16):
    expected_starting_text = (
        "Providers of high-risk AI systems shall:"
        " (a) ensure that their high-risk AI systems are compliant"
        " with the requirements set out in Section 2;"
    )

    chunks = parse_articles(article16)

    assert len(chunks) == 1
    assert chunks[0].title == "Obligations of providers of high-risk AI systems"
    assert chunks[0].id == "art16"
    assert chunks[0].paragraph is None
    assert chunks[0].text.startswith(expected_starting_text)


def test_multi_paragraph_article_gives_one_chunk_per_paragraph(article7):

    chunks = parse_articles(article7)

    assert len(chunks) == 3

    assert [chunk.id for chunk in chunks] == ["art7.par1", "art7.par2", "art7.par3"]
    assert all(chunk.title == "Amendments to Annex III" for chunk in chunks)


def test_article_text_is_normalised(article7):
    chunks = parse_articles(article7)

    for chunk in chunks:
        assert "\xa0" not in chunk.text
        assert "  " not in chunk.text
        assert chunk.text == chunk.text.strip()


def test_paragraph_keeps_its_number_and_points(article7):
    paragraph_2 = parse_articles(article7)[1]

    assert paragraph_2.text.startswith(
        "2. When assessing the condition under paragraph 1, point (b), the Commission"
    )
    assert (
        "(k) the extent to which existing Union law provides for: "
        "(i) effective measures of redress" in paragraph_2.text
    )


def test_article_text_excludes_heading_and_title(article4):
    (chunk,) = parse_articles(article4)

    assert chunk.text.startswith(
        "Providers and deployers of AI systems shall take measures"
    )


def test_parse_act_returns_all_kinds_in_document_order(recital, article4, annex6):
    html = recital + article4 + annex6

    chunks = parse_act(html)

    assert [chunk.id for chunk in chunks] == ["rct1", "art4", "anxVI"]


def test_parse_articles_returns_a_chunk_for_each_definition(article3):
    expected_ids = ["art3.pt1", "art3.pt2", "art3.pt3", "art3.pt45"]

    chunks = parse_articles(article3)

    assert len(chunks) == 4

    assert [chunk.id for chunk in chunks] == expected_ids
    assert all(
        chunk.title == "Definitions" and chunk.paragraph is None for chunk in chunks
    )


def test_definitions_starts_with_introduction(article3):
    expected_starting_text = (
        "For the purposes of this Regulation, the following definitions apply:"
    )
    extended_def1_starting_text = (
        expected_starting_text + " (1) ‘AI system’ means a machine-based system"
    )

    chunks = parse_articles(article3)

    assert chunks[0].text.startswith(extended_def1_starting_text)

    for chunk in chunks:
        assert chunk.text.startswith(expected_starting_text)


def test_definitions_contain_subtables_text(article3):
    contained_text_def45 = "(b) any other body or entity entrusted by Member State law"

    chunks = parse_articles(article3)

    definition_45 = next(c for c in chunks if c.id == "art3.pt45")

    assert contained_text_def45 in definition_45.text
