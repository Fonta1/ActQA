from collections.abc import Callable
from pathlib import Path

import pytest

from actqa.corpus import Chunk
from actqa.evaluation.gold import Category, GoldQuestion, Source, Wording
from actqa.evaluation.judgements import Judgement

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def article_chunk():
    """An article chunk with a title and text."""
    return Chunk(kind="article", text="Sample text", number="3", title="Sample title")


@pytest.fixture
def recital() -> str:
    """A recital in HTML"""
    return (FIXTURES / "recital_1.html").read_text(encoding="utf-8")


@pytest.fixture
def article16() -> str:
    """Article 16: text directly in the article (table included),
    no numbered paragraphs."""
    return (FIXTURES / "article_16.html").read_text(encoding="utf-8")


@pytest.fixture
def article4() -> str:
    """Article 4: text directly in the article, no numbered paragraphs."""
    return (FIXTURES / "article_4.html").read_text(encoding="utf-8")


@pytest.fixture
def article7() -> str:
    """Article 7: three numbered paragraphs,
    with lettered points and nested sub-points."""
    return (FIXTURES / "article_7.html").read_text(encoding="utf-8")


@pytest.fixture
def annex6() -> str:
    """Annex VI: Numbered points as divs, no sections."""
    return (FIXTURES / "annex_VI.html").read_text(encoding="utf-8")


@pytest.fixture
def annex11() -> str:
    """AnnexXI: Two sections;
    points in 2- and 3-column tables, with nested points."""
    return (FIXTURES / "annex_XI.html").read_text(encoding="utf-8")


@pytest.fixture
def article3() -> str:
    """Article3: numbered list of definitions"""
    return (FIXTURES / "article_3.html").read_text(encoding="utf-8")


@pytest.fixture
def fake_corpus() -> list[Chunk]:
    """Three tiny chunks whose BM25 statistics are easy to compute by hand."""
    c1 = Chunk(kind="article", text="the deployer", number="3")
    c2 = Chunk(kind="article", text="the provider", number="4")
    c3 = Chunk(kind="article", text="the the deployer", number="5")
    return [c1, c2, c3]


MakePair = Callable[[str, tuple[str, ...]], list[GoldQuestion]]


@pytest.fixture
def make_pair() -> MakePair:
    """Return a function building both wordings of a pair as GoldQuestions.

    The questions share the given labels; their text is "<pair> lex" and
    "<pair> user", so fake retrievers can be keyed on it.
    """

    def make(pair: str, relevant: tuple[str, ...]) -> list[GoldQuestion]:
        return [
            GoldQuestion(
                id=f"{pair}-{suffix}",
                pair=pair,
                wording=wording,
                question=f"{pair} {suffix}",
                relevant=relevant,
                category=Category.SINGLE,
                source=Source(pair[:3]),
            )
            for wording, suffix in [
                (Wording.LEXICAL, "lex"),
                (Wording.PARAPHRASE, "user"),
            ]
        ]

    return make


MakeJudgement = Callable[..., Judgement]


@pytest.fixture
def make_judgement() -> MakeJudgement:
    """Return a function building one Judgement, as a line of the judgements file.

    Only pair, chunk and relevant usually matter to a test; the text and the
    labels can be overridden when they do.
    """

    def make(
        pair: str,
        chunk: str,
        relevant: bool | None = None,
        *,
        text: str | None = None,
        labelled: tuple[str, ...] = ("rct1",),
    ) -> Judgement:
        return Judgement(
            pair=pair,
            questions=[f"{pair} lex", f"{pair} user"],
            labelled=labelled,
            chunk=chunk,
            text=text if text is not None else f"Text of {chunk}.",
            relevant=relevant,
        )

    return make
