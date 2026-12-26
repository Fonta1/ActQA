import hashlib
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
from actqa.evaluation.gold import load_gold, save_gold
from actqa.evaluation.judgements import append_judgements, load_pooled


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


@pytest.mark.parametrize("module", ["torch", "pandas"])
def test_importing_cli_does_not_import_heavy_modules(module):
    code = f"import sys, actqa.cli; sys.exit({module!r} in sys.modules)"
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


# --- gold merge --------------------------------------------------------------


@pytest.fixture
def merge_files(tmp_path, make_pair, make_judgement):
    """A gold set of two pairs: art01 fully judged (art3 relevant), art02 pending."""
    gold = tmp_path / "gold.jsonl"
    save_gold(make_pair("art01", ("art4",)) + make_pair("art02", ("art4",)), gold)
    judgements = tmp_path / "judgements.jsonl"
    append_judgements(
        judgements,
        [
            make_judgement("art01", "art3", True),
            make_judgement("art01", "art5", False),
            make_judgement("art02", "art5", None),
        ],
    )
    return gold, judgements


def _merge_argv(gold, judgements, *extra):
    return [
        "gold",
        "merge",
        "--gold",
        str(gold),
        "--judgements",
        str(judgements),
        *extra,
    ]


def test_gold_merge_without_write_reports_only(chunks_file, merge_files, capsys):
    gold, judgements = merge_files
    before = gold.read_text(encoding="utf-8")

    cli.main(_merge_argv(gold, judgements))

    assert capsys.readouterr().out.splitlines() == [
        "art01 +1 art3",
        "total 1 relevant ids to be added",
        "pending: 1 pairs",
    ]
    assert gold.read_text(encoding="utf-8") == before


def test_gold_merge_write_updates_gold_once(chunks_file, merge_files, capsys):
    gold, judgements = merge_files

    cli.main(_merge_argv(gold, judgements, "--write"))
    after_first = gold.read_text(encoding="utf-8")
    cli.main(_merge_argv(gold, judgements, "--write"))

    labels = {q.id: q.relevant for q in load_gold(gold)}
    assert labels["art01-lex"] == labels["art01-user"] == ("art4", "art3")
    assert labels["art02-lex"] == ("art4",)
    assert gold.read_text(encoding="utf-8") == after_first
    assert "art01 +0" in capsys.readouterr().out


def test_gold_merge_rejects_unknown_chunk(chunks_file, merge_files, make_judgement):
    gold, judgements = merge_files
    append_judgements(judgements, [make_judgement("art01", "art99", True)])
    before = gold.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="art99"):
        cli.main(_merge_argv(gold, judgements, "--write"))

    assert gold.read_text(encoding="utf-8") == before


def test_print_merge_statistics(make_pair, capsys):
    questions = make_pair("rct01", ("rct1",)) + make_pair("rct04", ("rct2",))
    new_labels = {"rct01": {"rct1", "rct8", "rct176"}, "rct04": set()}

    cli._print_merge_statistics(questions, new_labels, ["rct05", "rct06"])

    assert capsys.readouterr().out.splitlines() == [
        "rct01 +2 rct176 rct8",
        "rct04 +0",
        "total 2 relevant ids to be added",
        "pending: 2 pairs",
    ]


# --- evaluate ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "bm25"),
        (["--retrievers", "dense"], None),
        (["--baseline", "dense"], "dense"),
    ],
    ids=["default-bm25", "no-bm25-no-baseline", "explicit"],
)
def test_resolve_baseline(argv, expected):
    parser = cli.build_parser()
    args = parser.parse_args(["evaluate", *argv])

    cli._resolve_baseline(parser, args)

    assert args.baseline == expected


def test_resolve_baseline_rejects_baseline_not_evaluated(capsys):
    parser = cli.build_parser()
    args = parser.parse_args(
        ["evaluate", "--retrievers", "dense", "--baseline", "bm25"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli._resolve_baseline(parser, args)

    assert exc_info.value.code == 2
    assert "--baseline 'bm25' must be one of --retrievers" in capsys.readouterr().err


def test_evaluate_prints_and_writes_tables(chunks_file, gold_file, tmp_path, capsys):
    markdown = tmp_path / "results.md"

    cli.main(
        [
            "evaluate",
            "--retrievers",
            "bm25",
            "--gold",
            str(gold_file),
            "--markdown",
            str(markdown),
        ]
    )

    gold_hash = hashlib.sha256(gold_file.read_bytes()).hexdigest()
    out = capsys.readouterr().out
    assert gold_hash in out
    assert "Recall@5" in out
    assert "MRR@5" in out
    assert "lower bounds" not in out
    text = markdown.read_text(encoding="utf-8")
    assert gold_hash in text
    assert "## Recall@5" in text
    assert "## MRR@5" in text
    assert "| Retriever" in text
    assert text.endswith("\n")


def test_evaluate_warns_beyond_pool_depth(chunks_file, gold_file, capsys):
    cli.main(["evaluate", "--retrievers", "bm25", "--gold", str(gold_file), "-k", "6"])

    assert "scores are lower bounds" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], None),
        (["--long-chunks"], "bge-small"),
        (["--long-chunks", "--long-chunk-model", "bge-small"], "bge-small"),
    ],
    ids=["off", "flag-uses-default", "explicit"],
)
def test_resolve_long_chunk_model(argv, expected):
    parser = cli.build_parser()
    args = parser.parse_args(["evaluate", *argv])

    cli._resolve_long_chunk_model(parser, args)

    assert args.long_chunk_model == expected


def test_long_chunk_model_requires_long_chunks(capsys):
    parser = cli.build_parser()
    args = parser.parse_args(["evaluate", "--long-chunk-model", "bge-small"])

    with pytest.raises(SystemExit):
        cli._resolve_long_chunk_model(parser, args)

    assert (
        "--long-chunk-model only applies with --long-chunks" in capsys.readouterr().err
    )


@pytest.fixture
def two_pair_gold(tmp_path, make_pair):
    """art01 is answered by art3, art02 by art4; only art3 will count as long."""
    questions = [
        replace(q, question="Who is the deployer?")
        for q in make_pair("art01", ("art3",))
    ] + [
        replace(q, question="Who is the provider?")
        for q in make_pair("art02", ("art4",))
    ]
    path = tmp_path / "gold.jsonl"
    save_gold(questions, path)
    return path


def _evaluate_long(gold, *extra):
    return [
        "evaluate",
        "--retrievers",
        "bm25",
        "--gold",
        str(gold),
        "--long-chunks",
        *extra,
    ]


def test_evaluate_long_chunk_tables(
    chunks_file, two_pair_gold, tmp_path, monkeypatch, capsys
):
    counts = {"art3": 900, "art4": 100, "art5": 100}
    monkeypatch.setattr(cli, "_token_counts", lambda chunks, model: (counts, 512))
    markdown = tmp_path / "results.md"

    cli.main(_evaluate_long(two_pair_gold, "--markdown", str(markdown)))

    out = capsys.readouterr().out
    for heading in (
        "Recall@5 on long-chunk pairs",
        "Recall@5 on other pairs",
        "MRR@5 on long-chunk pairs",
        "MRR@5 on other pairs",
    ):
        assert heading in out
        assert f"## {heading}" in markdown.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ({"art3": 100, "art4": 100, "art5": 100}, "no long-chunk tables"),
        ({"art3": 900, "art4": 900, "art5": 900}, "no other-pairs tables"),
    ],
    ids=["none-long", "all-long"],
)
def test_evaluate_long_chunks_empty_side(
    chunks_file, two_pair_gold, monkeypatch, capsys, counts, message
):
    monkeypatch.setattr(cli, "_token_counts", lambda chunks, model: (counts, 512))

    cli.main(_evaluate_long(two_pair_gold))

    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("name", "expected"),
    [("bm25", "bm25"), ("dense", "dense (bge-small)")],
)
def test_retriever_label(name, expected):
    assert cli._retriever_label(name, "bge-small") == expected
