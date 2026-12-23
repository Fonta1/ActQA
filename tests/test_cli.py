import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from actqa import cli
from actqa.bm25 import BM25
from actqa.corpus import Chunk
from actqa.dataset import save_chunks
from actqa.dense import CachingEncoder, DenseRetriever
from actqa.evaluation.gold import save_gold
from actqa.evaluation.judgements import load_pooled


@pytest.fixture
def chunks_file(tmp_path, monkeypatch, fake_corpus):
    """Point the CLI at a chunk file holding the fake corpus."""
    path = tmp_path / "chunks.jsonl"
    save_chunks(fake_corpus, path)
    monkeypatch.setattr(cli, "AI_ACT_CHUNKS", path)
    return path


# --- argument parsing -------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "required"),
        (["query", "deployer", "-k", "0"], "must be positive"),
        (["query", "deployer", "--model", "bge-small"], "--model only applies"),
        (["query", "deployer", "--retriever", "tfidf"], "invalid choice"),
    ],
    ids=["no-command", "zero-k", "model-with-bm25", "unknown-retriever"],
)
def test_main_rejects_invalid_arguments(argv, message, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


# --- query end to end, with BM25 --------------------------------------------


def test_query_prints_header_and_ranked_results(chunks_file, capsys):
    cli.main(["query", "deployer", "-k", "2"])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["rank", "chunk", "score", "text"]
    assert [line.split()[1] for line in lines[1:]] == ["art3", "art5"]


def test_query_reports_no_matches(chunks_file, capsys):
    cli.main(["query", "sandbox"])

    assert capsys.readouterr().out.strip() == "No matching chunks."


# --- loading or building the dataset ----------------------------------------


def test_load_or_build_uses_existing_file(chunks_file, monkeypatch, fake_corpus):
    monkeypatch.setattr(cli, "build_dataset", _fail_if_called)

    assert cli.load_or_build_chunks() == fake_corpus


def test_load_or_build_builds_when_missing(tmp_path, monkeypatch, capsys, fake_corpus):
    monkeypatch.setattr(cli, "AI_ACT_CHUNKS", tmp_path / "missing.jsonl")
    monkeypatch.setattr(cli, "build_dataset", lambda: fake_corpus)

    assert cli.load_or_build_chunks() == fake_corpus
    assert "building it" in capsys.readouterr().err


def _fail_if_called():
    raise AssertionError("build_dataset should not be called")


# --- choosing the retriever -------------------------------------------------


class StubEncoder:
    """Stands in for SentenceTransformerEncoder and records how it was built."""

    def __init__(self, model_id, query_prompt=None, document_prompt=None):
        self.args = (model_id, query_prompt, document_prompt)
        self.fingerprint = f"stub:{model_id}"

    def encode_queries(self, texts):
        return np.ones((len(texts), 2))

    def encode_documents(self, texts):
        return np.ones((len(texts), 2))


def test_make_retriever_bm25(fake_corpus):
    assert isinstance(cli.make_retriever("bm25", None, fake_corpus), BM25)


def test_make_retriever_dense_wraps_known_model_in_cache(
    tmp_path, monkeypatch, fake_corpus
):
    monkeypatch.setattr(cli, "SentenceTransformerEncoder", StubEncoder)
    monkeypatch.setattr(cli, "EMBEDDING_CACHE", tmp_path)

    retriever = cli.make_retriever("dense", cli.DEFAULT_MODEL, fake_corpus)

    assert isinstance(retriever, DenseRetriever)
    assert isinstance(retriever.encoder, CachingEncoder)
    assert retriever.encoder.cache_dir == tmp_path
    model = cli.KNOWN_MODELS[cli.DEFAULT_MODEL]
    assert retriever.encoder.inner.args == (
        model.model_id,
        model.query_prompt,
        model.document_prompt,
    )


# --- output formatting ------------------------------------------------------


def test_print_results_collapses_whitespace_and_truncates(capsys):
    chunk = Chunk(
        kind="article", text="first line\n\n   second " + "x" * 200, number="1"
    )

    cli.print_results([("art1", 1.0)], [chunk], width=30)

    row = capsys.readouterr().out.splitlines()[1]
    assert row.endswith("  first line second xxxxxxxxx...")


# --- startup cost -----------------------------------------------------------


def test_importing_cli_does_not_import_torch():
    code = "import sys, actqa.cli; sys.exit('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code])

    assert result.returncode == 0


# --- gold pool ---------------------------------------------------------------


@pytest.fixture
def gold_file(tmp_path, make_pair):
    """A valid gold set with one pair about deployers, already labelled with art4."""
    questions = [
        replace(q, question="Who is the deployer?")
        for q in make_pair("art01", ("art4",))
    ]
    path = tmp_path / "gold.jsonl"
    save_gold(questions, path)
    return path


def _pool_argv(gold_file, judgements, *extra):
    return [
        "gold",
        "pool",
        "--retrievers",
        "bm25",
        "--gold",
        str(gold_file),
        "--judgements",
        str(judgements),
        *extra,
    ]


def test_gold_pool_without_write_only_reports(chunks_file, gold_file, tmp_path, capsys):
    judgements = tmp_path / "judgements.jsonl"

    cli.main(_pool_argv(gold_file, judgements))

    out = capsys.readouterr().out
    assert "art01    2" in out
    assert "total  2 chunks" in out
    assert not judgements.exists()


def test_gold_pool_write_appends_once(chunks_file, gold_file, tmp_path, capsys):
    judgements = tmp_path / "judgements.jsonl"

    cli.main(_pool_argv(gold_file, judgements, "--write"))
    cli.main(_pool_argv(gold_file, judgements, "--write"))

    # art4 is already labelled; the second run finds nothing new.
    assert load_pooled(judgements) == {"art01": {"art3", "art5"}}
    assert len(judgements.read_text(encoding="utf-8").splitlines()) == 2
    assert "total  0 chunks" in capsys.readouterr().out
