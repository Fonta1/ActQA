# src/actqa/bm25.py
import re

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens.

    A token is a run of word characters (letters, digits, underscore), so
    punctuation, hyphens and whitespace all separate tokens.
    """
    return _TOKEN_RE.findall(text.lower())
