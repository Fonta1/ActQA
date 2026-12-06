import re
from dataclasses import dataclass
from typing import Literal

from bs4 import BeautifulSoup, Tag

Kind = Literal["recital", "article", "annex"]
_PREFIX: dict[Kind, str] = {"recital": "rct", "article": "art", "annex": "anx"}
_HEADING_CLASSES = {"oj-ti-art", "eli-title"}
_ANNEX_HEADING_CLASS = "oj-doc-ti"
_DEFINITIONS_ARTICLE = "3"


@dataclass(frozen=True)
class Chunk:
    kind: Kind
    text: str
    number: str
    paragraph: int | None = None
    title: str | None = None
    point: int | None = None

    @property
    def id(self) -> str:
        """Stable structural identifier,
        e.g. 'rct12', 'art7.par2', 'art3.pt4', 'anxVI'."""
        chunk_id = f"{_PREFIX[self.kind]}{self.number}"
        if self.paragraph is not None:
            chunk_id += f".par{self.paragraph}"
        if self.point is not None:
            chunk_id += f".pt{self.point}"
        return chunk_id


def _parse_definitions(article: Tag, number: str, title: str | None) -> list[Chunk]:
    """Parse the definitions article and return a list of chunks."""
    chunks: list[Chunk] = []

    intro_p = article.find("p", class_="oj-normal", recursive=False)
    intro_sentence = _clean(intro_p.get_text(" "))

    tables = article.find_all("table", recursive=False)

    previous = 0
    for table in tables:
        label = _clean(table.find("td").get_text(" "))
        match = re.fullmatch(r"\((\d+)\)", label)
        if match is None:
            raise ValueError(f"Unexpected definition label: {label!r}")
        point = int(match.group(1))
        if point <= previous:
            raise ValueError(
                f"Definition {point} follows {previous}: labels out of order"
            )
        previous = point

        definition = _clean(table.get_text(" "))
        text = f"{intro_sentence} {definition}"
        chunks.append(
            Chunk(kind="article", text=text, number=number, title=title, point=point)
        )

    return chunks


def parse_articles(html: str) -> list[Chunk]:
    """Parse an HTML string and transform its articles into a list of chunks."""
    chunks: list[Chunk] = []

    soup = BeautifulSoup(html, "html.parser")
    articles = soup.find_all("div", id=re.compile(r"^art_\d+$"))
    for article in articles:
        number = article["id"].removeprefix("art_")
        title = _clean(article.find("p", class_="oj-sti-art").get_text(" "))

        if number == _DEFINITIONS_ARTICLE:
            chunks.extend(_parse_definitions(article, number, title))
            continue

        paragraphs = article.find_all(
            "div", id=re.compile(r"^\d{3}\.\d{3}$"), recursive=False
        )

        if paragraphs:
            for paragraph in paragraphs:
                p_number = int(paragraph["id"].split(".")[1])
                text = _clean(paragraph.get_text(" "))
                chunks.append(
                    Chunk(
                        kind="article",
                        text=text,
                        paragraph=p_number,
                        number=number,
                        title=title,
                    )
                )
        else:
            p_number = None
            children = [
                child
                for child in article.find_all(recursive=False)
                if _HEADING_CLASSES.isdisjoint(child.get("class", []))
            ]
            text = " ".join(_clean(child.get_text(" ")) for child in children)
            chunks.append(
                Chunk(
                    kind="article",
                    text=text,
                    paragraph=p_number,
                    number=number,
                    title=title,
                )
            )
    return chunks


def parse_recitals(html: str) -> list[Chunk]:
    """Parse an HTML string and transform its recitals into a list of chunks."""
    chunks: list[Chunk] = []

    soup = BeautifulSoup(html, "html.parser")
    recitals = soup.find_all("div", id=re.compile(r"^rct_\d+$"))
    for recital in recitals:
        number = recital["id"].removeprefix("rct_")
        text = _clean(recital.get_text(" "))
        chunks.append(Chunk(kind="recital", text=text, number=number))
    return chunks


def parse_annexes(html: str) -> list[Chunk]:
    """Parse an HTML string and transform its annexes into a list of chunks."""
    chunks: list[Chunk] = []

    soup = BeautifulSoup(html, "html.parser")
    annexes = soup.find_all("div", id=re.compile(r"^anx_[IVXLC]+$"))
    for annex in annexes:
        headings = annex.find_all("p", class_=_ANNEX_HEADING_CLASS, recursive=False)
        title = _clean(headings[1].get_text(" ")) if len(headings) > 1 else None

        body = [
            child
            for child in annex.find_all(recursive=False)
            if _ANNEX_HEADING_CLASS not in child.get("class", [])
        ]
        text = " ".join(_clean(child.get_text(" ")) for child in body)

        chunks.append(
            Chunk(
                kind="annex",
                number=annex["id"].removeprefix("anx_"),
                title=title,
                text=text,
            )
        )
    return chunks


def parse_act(html: str) -> list[Chunk]:
    recitals = parse_recitals(html)
    articles = parse_articles(html)
    annexes = parse_annexes(html)
    return recitals + articles + annexes


def _clean(text: str) -> str:
    return " ".join(text.split())
