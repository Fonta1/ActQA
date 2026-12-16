"""Command-line entry point: build the AI Act chunk dataset."""

import argparse
import sys
from collections import Counter
from pathlib import Path

from actqa.bm25 import BM25
from actqa.corpus import Chunk, parse_act
from actqa.dataset import load_chunks, save_chunks
from actqa.dense import (
    KNOWN_MODELS,
    CachingEncoder,
    DenseRetriever,
    SentenceTransformerEncoder,
)
from actqa.retrieval import Retriever
from actqa.source import AI_ACT_CACHE, AI_ACT_SHA256, AI_ACT_URL, load_source

AI_ACT_CHUNKS = Path("data/ai_act_chunks.jsonl")
EMBEDDING_CACHE = Path("data/embeddings")
DEFAULT_MODEL = "bge-small"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="actqa", description="Retrieval over the EU AI Act."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser(
        "build", help="Download the AI Act and write the chunk dataset."
    )
    query = subcommands.add_parser("query", help="Search the AI Act.")
    query.add_argument("text", help="The question or keywords to search for.")
    query.add_argument(
        "--retriever",
        choices=["bm25", "dense"],
        default="bm25",
        help="Retrieval method (default: bm25).",
    )
    query.add_argument(
        "--model",
        choices=sorted(KNOWN_MODELS),
        default=None,
        help=(
            f"Embedding model, used with --retriever dense (default: {DEFAULT_MODEL})."
        ),
    )
    query.add_argument(
        "-k", type=_positive_int, default=3, help="Number of results (default: 3)."
    )
    return parser


def _positive_int(value: str) -> int:
    """argparse type: an integer greater than zero."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {number}")
    return number


def _resolve_model(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject --model with bm25, and apply the default model for dense."""
    if args.retriever == "bm25" and args.model is not None:
        parser.error("--model only applies to --retriever dense")
    if args.model is None:
        args.model = DEFAULT_MODEL


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        cmd_build()
    elif args.command == "query":
        _resolve_model(parser, args)
        cmd_query(args)


def cmd_build() -> None:
    """The `build` command: build the dataset and print a summary."""
    chunks = build_dataset()
    counts = Counter(chunk.kind for chunk in chunks)
    print(f"Wrote {len(chunks)} chunks to {AI_ACT_CHUNKS}")
    for kind in ("recital", "article", "annex"):
        print(f"  {kind:8} {counts[kind]}")


def build_dataset() -> list[Chunk]:
    """Download (or load from cache) the AI Act, parse it and save the chunks."""
    html = load_source(AI_ACT_URL, AI_ACT_CACHE, AI_ACT_SHA256).decode("utf-8")
    chunks = parse_act(html)
    save_chunks(chunks, AI_ACT_CHUNKS)
    return chunks


def cmd_query(args: argparse.Namespace) -> None:
    """The `query` command: search the chunks and print the top results."""
    chunks = load_or_build_chunks()
    retriever = make_retriever(args.retriever, args.model, chunks)
    results = retriever.search(args.text, k=args.k)
    print_results(results, chunks)


def load_or_build_chunks() -> list[Chunk]:
    """Load the chunk dataset, building it first if it does not exist."""
    if AI_ACT_CHUNKS.exists():
        return load_chunks(AI_ACT_CHUNKS)
    print(
        "Chunk dataset not found; building it (downloads the AI Act)...",
        file=sys.stderr,
    )
    return build_dataset()


def make_retriever(name: str, model_name: str, chunks: list[Chunk]) -> Retriever:
    """Build the retriever selected on the command line."""
    if name == "bm25":
        return BM25(chunks)
    model = KNOWN_MODELS[model_name]
    encoder = SentenceTransformerEncoder(
        model.model_id,
        query_prompt=model.query_prompt,
        document_prompt=model.document_prompt,
    )
    return DenseRetriever(chunks, CachingEncoder(encoder, EMBEDDING_CACHE))


def print_results(
    results: list[tuple[str, float]], chunks: list[Chunk], width: int = 80
) -> None:
    """Print one line per result: rank, chunk ID, score and the start of its text."""
    if not results:
        print("No matching chunks.")
        return
    texts = {chunk.id: chunk.text for chunk in chunks}
    print(f"{'rank':>4}  {'chunk':<14} {'score':>6}  text")
    for rank, (chunk_id, score) in enumerate(results, start=1):
        snippet = " ".join(texts[chunk_id].split())
        if len(snippet) > width:
            snippet = snippet[: width - 3] + "..."
        print(f"{rank:>4}  {chunk_id:<14} {score:>6.2f}  {snippet}")
