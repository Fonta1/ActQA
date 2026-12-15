import math

import numpy as np
import pytest

from actqa.bm25 import tokenize
from actqa.corpus import Chunk
from actqa.dense import DenseRetriever


class FakeEncoder:
    """Encoder with one axis per known word, so expected rankings are obvious."""

    def __init__(self):
        self.embeddings = {
            "deployer": np.array([1.0, 0.0, 0.0, 0.0]),
            "provider": np.array([0.0, 1.0, 0.0, 0.0]),
            "sandbox": np.array([0.0, 0.0, 1.0, 0.0]),
            "the": np.array([0.0, 0.0, 0.0, 1.0]),
        }

        self.query_calls: list[list[str]] = []
        self.document_calls: list[list[str]] = []

    def _encode(self, texts: list[str]) -> np.ndarray:
        encoding = np.zeros((len(texts), 4))
        for idx, text in enumerate(texts):
            for word in tokenize(text):
                if word in self.embeddings:
                    encoding[idx] += self.embeddings[word]
        return encoding

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        self.query_calls.append(texts)

        return self._encode(texts)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.document_calls.append(texts)

        return self._encode(texts)


def test_dense_search_returns_hand_computed_cosines(fake_corpus):
    fake_encoder = FakeEncoder()

    retriever = DenseRetriever(chunks=fake_corpus, encoder=fake_encoder)
    results = retriever.search("the deployer", k=10)

    assert [chunk_id for chunk_id, _ in results] == ["art3", "art5", "art4"]
    assert [score for _, score in results] == pytest.approx(
        [1.0, 3 / math.sqrt(10), 0.5], abs=1e-3
    )  # hand computation


def test_dense_encodes_documents_once_and_query_as_list(fake_corpus):
    fake_encoder = FakeEncoder()

    retriever = DenseRetriever(chunks=fake_corpus, encoder=fake_encoder)
    retriever.search("the deployer")

    assert fake_encoder.query_calls == [["the deployer"]]
    assert fake_encoder.document_calls == [
        ["the deployer", "the provider", "the the deployer"]
    ]


CORPUS_WITH_UNKNOWN_CHUNK = [
    Chunk(kind="article", text="the deployer", number="3"),
    Chunk(kind="article", text="operator shall", number="4"),
    Chunk(kind="article", text="the the deployer", number="5"),
]


@pytest.mark.filterwarnings("error")
def test_dense_zero_vector_chunk_scores_zero_without_warning():
    fake_encoder = FakeEncoder()

    retriever = DenseRetriever(chunks=CORPUS_WITH_UNKNOWN_CHUNK, encoder=fake_encoder)
    results = retriever.search("the deployer")

    assert np.all(retriever.norm_chunks_embeddings[1] == 0)
    assert dict(results)["art4"] == 0.0


def test_dense_rows_are_unit_norm(fake_corpus):
    retriever = DenseRetriever(fake_corpus, FakeEncoder())

    norms = np.linalg.norm(retriever.norm_chunks_embeddings, axis=1)

    assert norms == pytest.approx(np.ones(len(fake_corpus)))


def test_dense_search_breaks_ties_by_corpus_order():
    chunks = [
        Chunk(kind="article", text="the provider", number="1"),
        Chunk(kind="article", text="the deployer", number="2"),
        Chunk(kind="article", text="the deployer", number="3"),
    ]
    retriever = DenseRetriever(chunks, FakeEncoder())

    results = retriever.search("deployer")

    assert [chunk_id for chunk_id, _ in results] == ["art2", "art3", "art1"]


@pytest.mark.parametrize(("k", "expected_length"), [(2, 2), (3, 3), (10, 3)])
def test_dense_search_returns_min_of_k_and_corpus_size(fake_corpus, k, expected_length):
    retriever = DenseRetriever(fake_corpus, FakeEncoder())

    assert len(retriever.search("the deployer", k=k)) == expected_length


def test_dense_search_returns_python_types(fake_corpus):
    retriever = DenseRetriever(fake_corpus, FakeEncoder())

    for chunk_id, score in retriever.search("the deployer"):
        assert type(chunk_id) is str
        assert type(score) is float  # not np.float64


def test_dense_rejects_empty_chunks():
    with pytest.raises(ValueError, match="Empty list of chunks"):
        DenseRetriever([], FakeEncoder())


@pytest.mark.parametrize(
    ("query", "k", "match"),
    [
        ("the deployer", 0, "k parameter"),
        ("the deployer", -1, "k parameter"),
        ("", 10, "Empty query"),
        ("   ", 10, "Empty query"),
        ("operator shall", 10, "norm is zero"),
    ],
    ids=["zero-k", "negative-k", "empty", "whitespace", "zero-vector"],
)
def test_dense_search_rejects_invalid_input(fake_corpus, query, k, match):
    retriever = DenseRetriever(fake_corpus, FakeEncoder())

    with pytest.raises(ValueError, match=match):
        retriever.search(query, k=k)
