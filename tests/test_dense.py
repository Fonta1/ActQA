import math

import numpy as np
import pytest

from actqa.bm25 import tokenize
from actqa.corpus import Chunk
from actqa.dense import CachingEncoder, DenseRetriever, _cache_key


class FakeEncoder:
    """Encoder with one axis per known word, so expected rankings are obvious."""

    def __init__(self, fingerprint: str = "fake"):
        self.embeddings = {
            "deployer": np.array([1.0, 0.0, 0.0, 0.0]),
            "provider": np.array([0.0, 1.0, 0.0, 0.0]),
            "sandbox": np.array([0.0, 0.0, 1.0, 0.0]),
            "the": np.array([0.0, 0.0, 0.0, 1.0]),
        }

        self.fingerprint = fingerprint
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
    retriever = DenseRetriever(chunks=fake_corpus, encoder=FakeEncoder())

    results = retriever.search("the deployer", k=10)

    assert [chunk_id for chunk_id, _ in results] == ["art3", "art5", "art4"]
    assert [score for _, score in results] == pytest.approx(
        [1.0, 3 / math.sqrt(10), 0.5]
    )


def test_dense_encodes_documents_once_and_query_as_list(fake_corpus):
    fake_encoder = FakeEncoder()

    retriever = DenseRetriever(chunks=fake_corpus, encoder=fake_encoder)
    retriever.search("the deployer")

    assert fake_encoder.query_calls == [["the deployer"]]
    assert fake_encoder.document_calls == [
        ["the deployer", "the provider", "the the deployer"]
    ]


@pytest.mark.filterwarnings("error")
def test_dense_zero_vector_chunk_scores_zero_without_warning():
    chunks = [
        Chunk(kind="article", text="the deployer", number="3"),
        Chunk(kind="article", text="operator shall", number="4"),
        Chunk(kind="article", text="the the deployer", number="5"),
    ]

    retriever = DenseRetriever(chunks=chunks, encoder=FakeEncoder())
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


def test_caching_encoder_passes_queries_through_without_caching(tmp_path):
    encoder = FakeEncoder()

    CachingEncoder(encoder, tmp_path).encode_queries(["the deployer"])

    assert encoder.query_calls == [["the deployer"]]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("second_texts", "second_fingerprint"),
    [(["the provider"], "fake"), (["the deployer"], "other")],
    ids=["different-texts", "different-fingerprint"],
)
def test_caching_encoder_misses_on_different_inputs(
    tmp_path, second_texts, second_fingerprint
):
    first = FakeEncoder(fingerprint="fake")
    second = FakeEncoder(fingerprint=second_fingerprint)

    CachingEncoder(first, tmp_path).encode_documents(["the deployer"])
    CachingEncoder(second, tmp_path).encode_documents(second_texts)

    assert len(first.document_calls) == 1
    assert len(second.document_calls) == 1
    assert len(list(tmp_path.glob("*.npy"))) == 2


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("f", ["ab", "c"]), ("f", ["a", "bc"])),
        (("f", ["a", "b"]), ("f", ["b", "a"])),
        (("f", ["x"]), ("g", ["x"])),
    ],
    ids=["split-boundary", "order", "fingerprint"],
)
def test_cache_key_differs_for_different_inputs(first, second):
    assert _cache_key(*first) != _cache_key(*second)


def test_cache_key_is_deterministic():
    assert _cache_key("f", ["a", "b"]) == _cache_key("f", ["a", "b"])


def test_caching_encoder_recomputes_cache_with_wrong_shape(tmp_path):
    encoder = FakeEncoder()
    texts = ["the deployer", "the provider"]
    cache_file = tmp_path / f"{_cache_key(encoder.fingerprint, texts)}.npy"
    np.save(cache_file, np.zeros((1, 4)))  # one row instead of two

    result = CachingEncoder(encoder, tmp_path).encode_documents(texts)

    assert len(encoder.document_calls) == 1
    assert result.shape == (2, 4)
    assert np.load(cache_file).shape == (2, 4)  # overwritten


def test_caching_encoder_correctly_retrieves_stored_data(tmp_path):
    encoder1 = FakeEncoder()
    encoder2 = FakeEncoder()
    texts = ["the deployer", "the provider"]
    cache_dir = tmp_path / "embeddings"

    fresh = CachingEncoder(encoder1, cache_dir).encode_documents(texts)
    cached = CachingEncoder(encoder2, cache_dir).encode_documents(texts)

    np.testing.assert_array_equal(fresh, cached)
    assert len(encoder1.document_calls) == 1
    assert len(encoder2.document_calls) == 0
    assert len(list(cache_dir.glob("*.npy"))) == 1
    assert cached.dtype == fresh.dtype


def test_caching_encoder_recomputes_on_corrupted_files(tmp_path):
    encoder = FakeEncoder()
    texts = ["the deployer", "the provider"]
    cache_file = tmp_path / f"{_cache_key(encoder.fingerprint, texts)}.npy"
    cache_file.write_bytes(b"not a numpy file")

    result = CachingEncoder(encoder, tmp_path).encode_documents(texts)

    assert len(encoder.document_calls) == 1
    assert result.shape == (2, 4)
    assert np.load(cache_file).shape == (2, 4)  # overwritten
