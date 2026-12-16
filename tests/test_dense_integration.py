import pytest

from actqa.corpus import Chunk
from actqa.dense import DenseRetriever, SentenceTransformerEncoder

BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


@pytest.fixture(scope="session")
def bge_encoder():
    return SentenceTransformerEncoder(BGE_SMALL, query_prompt=BGE_QUERY_PROMPT)


@pytest.mark.slow
def test_sentence_transformer_encoder_shapes(bge_encoder):
    assert bge_encoder.encode_queries(["obligations of deployers"]).shape == (1, 384)
    assert bge_encoder.encode_documents(["first text", "second text"]).shape == (2, 384)


@pytest.mark.slow
def test_sentence_transformer_encoder_ranks_relevant_text_first(bge_encoder):
    chunks = [
        Chunk(
            kind="article", text="The weather in Brussels was rainy today.", number="1"
        ),
        Chunk(
            kind="article",
            text="Deployers of high-risk AI systems shall monitor their operation.",
            number="2",
        ),
    ]
    retriever = DenseRetriever(chunks, bge_encoder)

    results = retriever.search("What must deployers of high-risk systems do?")

    assert results[0][0] == "art2"
