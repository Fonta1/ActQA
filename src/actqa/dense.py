import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from actqa.corpus import Chunk
from actqa.source import sha256_hex

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmbeddingModel:
    """A known embedding model and the prompts to use with it.

    A prompt of ``None`` keeps the prompt from the model's own configuration.
    """

    model_id: str
    query_prompt: str | None = None
    document_prompt: str | None = None


KNOWN_MODELS: dict[str, EmbeddingModel] = {
    "bge-small": EmbeddingModel(
        "BAAI/bge-small-en-v1.5",
        query_prompt="Represent this sentence for searching relevant passages: ",
    ),
}


class Encoder(Protocol):
    """Anything that turns texts into embedding vectors.

    Queries and documents are encoded separately because many retrieval
    models treat them differently (for example, a prefix on queries).
    """

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per query, as an array of shape (len(texts), d)."""
        ...

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per document, as an array of shape (len(texts), d)."""
        ...


class FingerprintedEncoder(Encoder, Protocol):
    @property
    def fingerprint(self) -> str:
        """Returns a unique fingerprint identifying the encoder."""
        ...


def _cache_key(fingerprint: str, texts: list[str]) -> str:
    return sha256_hex(json.dumps([fingerprint, texts]).encode("utf-8"))


class CachingEncoder(Encoder):
    def __init__(self, inner: FingerprintedEncoder, cache_dir: Path) -> None:
        self.inner = inner
        self.cache_dir = cache_dir

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per query, as an array of shape (len(texts), d)."""
        return self.inner.encode_queries(texts)

    def _encode_and_store(self, texts: list[str], cache_file: Path) -> np.ndarray:
        embeddings = self.inner.encode_documents(texts)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, embeddings)
        return embeddings

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per document, as an array of shape (len(texts), d).
        Loads embedding from the cache if they have already been computed.
        """
        cache_key = _cache_key(self.inner.fingerprint, texts)
        cache_file = self.cache_dir / f"{cache_key}.npy"

        if cache_file.exists():
            try:
                embeddings = np.load(cache_file)
            except ValueError, EOFError, OSError:
                pass
            else:
                if embeddings.shape[0] == len(texts):
                    return embeddings

        return self._encode_and_store(texts, cache_file)


class SentenceTransformerEncoder(FingerprintedEncoder):
    """Encoder backed by a sentence-transformers model.

    Queries and documents are encoded with the model's "query" and
    "document" prompts. A prompt passed to the constructor replaces the one
    in the model's configuration, which is needed for models that document a
    prompt but do not configure it (for example, bge-small-en-v1.5).
    """

    def __init__(
        self,
        model_name: str,
        query_prompt: str | None = None,
        document_prompt: str | None = None,
        device: str | None = None,
    ) -> None:
        """Load the model.

        Args:
            model_name: A Hugging Face model ID or a local path.
            query_prompt: Text prepended to every query. ``None`` uses the
                model's configured query prompt, which may be empty.
            document_prompt: Text prepended to every document. ``None`` uses
                the model's configured document prompt, which may be empty.
            device: For example ``"cpu"`` or ``"cuda"``. ``None`` lets
                sentence-transformers choose.
        """
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model: SentenceTransformer = SentenceTransformer(model_name, device=device)
        self.query_prompt = query_prompt
        self.document_prompt = document_prompt

    @property
    def fingerprint(self) -> str:
        return json.dumps([self.model_name, self.document_prompt])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per query, as an array of shape (len(texts), d)."""
        return self.model.encode_query(texts, prompt=self.query_prompt)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per document, as an array of shape (len(texts), d)."""
        return self.model.encode_document(texts, prompt=self.document_prompt)


class DenseRetriever:
    """Dense retrieval by cosine similarity between embeddings.

    Chunk embeddings are computed and normalised once, in the constructor.
    Each query is then one matrix-vector product against all chunks. The
    embedding model is supplied as an ``Encoder``, so models can be swapped
    and tests can run without one.
    """

    def __init__(self, chunks: Sequence[Chunk], encoder: Encoder) -> None:
        """Embed and normalise the chunks.

        Args:
            chunks: The corpus to search, in the order used to break ties.
            encoder: The embedding model.

        Raises:
            ValueError: If ``chunks`` is empty.

        A chunk whose embedding is the zero vector is kept, with cosine 0
        against every query.
        """

        if not chunks:
            raise ValueError("Empty list of chunks is not supported")

        self.encoder = encoder
        self.ids = [chunk.id for chunk in chunks]
        raw_chunks_embeddings = self.encoder.encode_documents(
            [chunk.text for chunk in chunks]
        )

        chunks_norm = np.linalg.norm(raw_chunks_embeddings, axis=1, keepdims=True)
        self.norm_chunks_embeddings = raw_chunks_embeddings / np.where(
            chunks_norm == 0, 1.0, chunks_norm
        )

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the k chunks most similar to the query.

        Args:
            query: Free text.
            k: Number of results.

        Returns:
            ``(chunk_id, cosine)`` pairs, highest cosine first. Every chunk
            has a score, so the list always has ``min(k, number of chunks)``
            entries. Equal scores keep corpus order.

        Raises:
            ValueError: If ``k`` is not positive, the query is blank, or the
                query embeds to the zero vector.
        """

        if k <= 0:
            raise ValueError(f"k parameter must be positive, got {k}")

        if not query.strip():
            raise ValueError("Empty query is not supported")

        raw_query_embedding = self.encoder.encode_queries([query])[0]
        query_norm = np.linalg.norm(raw_query_embedding)

        if query_norm == 0:
            raise ValueError("Query norm is zero, invalid query input")

        norm_query_embedding = raw_query_embedding / query_norm

        cosine_scores = (
            self.norm_chunks_embeddings @ norm_query_embedding
        )  # (N, d) @ (d,) -> (N,)
        sort_index = np.argsort(cosine_scores, descending=True, stable=True)[:k]
        result = [(self.ids[idx], float(cosine_scores[idx])) for idx in sort_index]

        return result
