# src/actqa/bm25.py
import math
import re
from collections import Counter
from collections.abc import Sequence
from statistics import mean

from actqa.corpus import Chunk

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens.

    A token is a run of word characters (letters, digits, underscore), so
    punctuation, hyphens and whitespace all separate tokens.
    """
    return _TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(
        self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75
    ) -> None:

        if not chunks:
            raise ValueError("Empty chunk list is not supported")
        if k1 < 0:
            raise ValueError(f"k1 parameter can not be negative, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.k1 = k1
        self.b = b
        self.chunks_number = len(chunks)
        self.tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.chunks_ids: list[str] = [chunk.id for chunk in chunks]
        self.chunks_length: list[int] = []

        for chunk in chunks:
            tokens = tokenize(chunk.text)
            counter = Counter(tokens)
            self.tf.append(counter)
            self.chunks_length.append(len(tokens))
            self.df.update(counter.keys())

        self.avg_chunk_length = mean(self.chunks_length)

        if self.avg_chunk_length == 0:
            raise ValueError(
                "The average token chunk length can not be 0."
                " All chunks are empty after tokenization"
            )

        self.idf = {
            term: math.log((self.chunks_number - df + 0.5) / (df + 0.5) + 1)
            for term, df in self.df.items()
        }

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]: ...
