from dataclasses import dataclass
from typing import Literal

Kind = Literal["recital", "article", "annex"]
_PREFIX: dict[Kind, str] = {"recital": "rct", "article": "art", "annex": "anx"}


@dataclass(frozen=True)
class Chunk:
    kind: Kind
    text: str
    number: str
    paragraph: int | None = None
    title: str | None = None

    @property
    def id(self) -> str:
        """Return a unique identifier for the chunk."""
        if self.paragraph is None:
            return f"{_PREFIX[self.kind]}{self.number}"
        else:
            return f"{_PREFIX[self.kind]}{self.number}.par{self.paragraph}"
