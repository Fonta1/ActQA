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
    """Okapi BM25 keyword retrieval over a fixed set of chunks.

    The index is built once, in the constructor: term counts per chunk,
    document frequencies, IDF weights and the length normalisation of each
    chunk. Each query then only sums precomputed quantities.
    """

    def __init__(
        self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75
    ) -> None:
        """Build the index.

        Args:
            chunks: The corpus to search, in the order used to break ties.
            k1: Term-frequency saturation. 0 counts only whether a term is
                present; larger values let repeated terms count for longer.
            b: Strength of length normalisation, from 0 (none) to 1 (full).

        Raises:
            ValueError: If ``chunks`` is empty, ``k1`` is negative, ``b`` is
                outside [0, 1], or every chunk is empty after tokenization.
        """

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
            raise ValueError("All chunks are empty after tokenization")

        self.length_norms: list[float] = []
        for length in self.chunks_length:
            self.length_norms.append(
                self.k1 * (1 - self.b + (self.b * length / self.avg_chunk_length))
            )

        self.idf = {
            term: math.log((self.chunks_number - df + 0.5) / (df + 0.5) + 1)
            for term, df in self.df.items()
        }

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the chunks that best match the query.

        Args:
            query: Free text, tokenized like the chunks.
            k: Maximum number of results.

        Returns:
            Up to ``k`` ``(chunk_id, score)`` pairs, highest score first.
            Chunks scoring 0 (no query term in common) are left out, so the
            list can be shorter than ``k`` or empty. Equal scores keep corpus
            order.

        Raises:
            ValueError: If ``k`` is not positive, or the query has no tokens.
        """
        if k <= 0:
            raise ValueError(f"k parameter must be positive, got {k}")

        q_tokens = tokenize(query)
        if not q_tokens:
            raise ValueError("Empty query after tokenization is not supported")

        results = []
        for chunk_id, counts, length_norm in zip(
            self.chunks_ids, self.tf, self.length_norms, strict=True
        ):
            score = 0.0
            for token in q_tokens:
                tf = counts[token]
                if tf == 0:
                    continue
                weighted_tf = (tf * (self.k1 + 1)) / (tf + length_norm)
                score += self.idf[token] * weighted_tf
            if score > 0:
                results.append((chunk_id, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
