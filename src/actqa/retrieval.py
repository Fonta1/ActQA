from typing import Protocol


class Retriever(Protocol):
    """Anything that ranks the chunks of a corpus for a query."""

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the chunks most relevant to a query, best first.

        Args:
            query: The text to search for.
            k: The maximum number of results to return.

        Returns:
            Up to ``k`` ``(chunk_id, score)`` pairs, sorted by decreasing score.
            Higher scores mean more relevant. Scores are comparable only
            within one retriever's results. Fewer than ``k`` pairs may be
            returned.

        Raises:
            ValueError: If ``k`` is not positive or the query cannot be searched.
        """
        ...
