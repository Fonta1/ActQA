"""Command-line interface for ActQA."""

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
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
from actqa.evaluation.gold import (
    GoldQuestion,
    add_labels,
    check_labels,
    load_gold,
    save_gold,
)
from actqa.evaluation.judgements import (
    POOL_DEPTH,
    append_judgements,
    build_pool_records,
    build_pools,
    load_new_labels,
    load_pooled,
)
from actqa.retrieval import Retriever
from actqa.source import AI_ACT_CACHE, AI_ACT_SHA256, AI_ACT_URL, load_source

AI_ACT_CHUNKS = Path("data/ai_act_chunks.jsonl")
EMBEDDING_CACHE = Path("data/embeddings")
DEFAULT_MODEL = "bge-small"
DEFAULT_BASELINE = "bm25"

GOLD_FILE = Path("evaluation/gold.jsonl")
JUDGEMENTS_FILE = Path("evaluation/judgements.jsonl")
RESULTS_FILE = Path("evaluation/results.md")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="actqa", description="Retrieval over the EU AI Act."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    # --- build command -------------------------------------------------------
    subcommands.add_parser(
        "build", help="Download the AI Act and write the chunk dataset."
    )

    # --- query command -------------------------------------------------------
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

    # --- gold pool and merge commands ------------------------------------------
    gold = subcommands.add_parser("gold", help="Pool or merge gold candidate chunks.")
    gold_commands = gold.add_subparsers(dest="gold_command", required=True)
    pool = gold_commands.add_parser(
        "pool", help="Pool candidate chunks for judging the gold set."
    )
    pool.add_argument(
        "-k",
        type=_positive_int,
        default=POOL_DEPTH,
        help=f"Results per retriever and question (default: {POOL_DEPTH}).",
    )
    pool.add_argument(
        "--retrievers",
        nargs="+",
        choices=["bm25", "dense"],
        default=["bm25", "dense"],
        help="Retrievers to pool from (default: both).",
    )
    pool.add_argument(
        "--write",
        action="store_true",
        help="Append the new candidates to the judgements file.",
    )
    pool.add_argument(
        "--gold",
        type=Path,
        default=GOLD_FILE,
        help=f"Gold questions file (default: {GOLD_FILE}).",
    )
    pool.add_argument(
        "--judgements",
        type=Path,
        default=JUDGEMENTS_FILE,
        help=f"Judgements file (default: {JUDGEMENTS_FILE}).",
    )

    merge = gold_commands.add_parser(
        "merge", help="Merge the judged candidate chunks in the pool with the gold set."
    )
    merge.add_argument(
        "--write",
        action="store_true",
        help="Update the gold set file.",
    )
    merge.add_argument(
        "--gold",
        type=Path,
        default=GOLD_FILE,
        help=f"Gold questions file (default: {GOLD_FILE}).",
    )
    merge.add_argument(
        "--judgements",
        type=Path,
        default=JUDGEMENTS_FILE,
        help=f"Judgements file (default: {JUDGEMENTS_FILE}).",
    )

    # --- evaluate command ------------------------------------------
    evaluate = subcommands.add_parser(
        "evaluate", help="Evaluate retrievers on the gold questions."
    )
    evaluate.add_argument(
        "-k",
        type=_positive_int,
        default=POOL_DEPTH,
        help=f"Results per retriever and question (default: {POOL_DEPTH}).",
    )
    evaluate.add_argument(
        "--retrievers",
        nargs="+",
        choices=["bm25", "dense"],
        default=["bm25", "dense"],
        help="Retrievers to evaluate (default: both).",
    )
    evaluate.add_argument(
        "--baseline",
        choices=["bm25", "dense"],
        default=None,
        help=(
            f"Retriever the others are compared with"
            f" (default: {DEFAULT_BASELINE}, if evaluated)."
        ),
    )
    evaluate.add_argument(
        "--gold",
        type=Path,
        default=GOLD_FILE,
        help=f"Gold questions file (default: {GOLD_FILE}).",
    )
    evaluate.add_argument(
        "--markdown",
        type=Path,
        nargs="?",
        const=RESULTS_FILE,
        default=None,
        help=f"Also write the tables as Markdown (default path: {RESULTS_FILE}).",
    )
    evaluate.add_argument(
        "--long-chunks",
        action="store_true",
        help="Also break the results down by long-chunk pairs.",
    )
    evaluate.add_argument(
        "--long-chunk-model",
        choices=sorted(KNOWN_MODELS),
        default=None,
        help=(
            "Model whose tokenizer and window define long chunks, used with "
            f"--long-chunks (default: {DEFAULT_MODEL})."
        ),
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


def _resolve_baseline(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Default the baseline to bm25 when it is evaluated; reject one not evaluated.

    Without bm25 among the retrievers and no --baseline, there is no baseline,
    and the tables have no comparison rows.
    """

    if args.baseline is None and DEFAULT_BASELINE in args.retrievers:
        args.baseline = DEFAULT_BASELINE
    if args.baseline is not None and args.baseline not in args.retrievers:
        parser.error(f"--baseline {args.baseline!r} must be one of --retrievers")


def _resolve_long_chunk_model(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject --long-chunk-model without --long-chunks; default it with the flag."""
    if args.long_chunk_model is not None and not args.long_chunks:
        parser.error("--long-chunk-model only applies with --long-chunks")
    if args.long_chunks and args.long_chunk_model is None:
        args.long_chunk_model = DEFAULT_MODEL


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        cmd_build()
    elif args.command == "query":
        _resolve_model(parser, args)
        cmd_query(args)
    elif args.command == "gold":
        if args.gold_command == "pool":
            cmd_gold_pool(args)
        elif args.gold_command == "merge":
            cmd_gold_merge(args)
    elif args.command == "evaluate":
        _resolve_baseline(parser, args)
        _resolve_long_chunk_model(parser, args)
        cmd_evaluate(args)


# --- gold merge command ---------------------------------------------------


def cmd_gold_merge(args: argparse.Namespace) -> None:
    """Merge the fully judged pairs' relevant chunks into the gold set.

    Reports what each pair would gain and how many pairs are still pending; with
    --write, saves the updated gold set.
    """

    questions = load_gold(args.gold)
    new_labels = load_new_labels(args.judgements)
    updated = add_labels(questions, new_labels)
    check_labels(updated, (c.id for c in load_or_build_chunks()))

    pooled_pairs = load_pooled(args.judgements).keys()
    pending = sorted(set(pooled_pairs) - set(new_labels))
    _print_merge_statistics(questions, new_labels, pending)

    if not args.write:
        return

    save_gold(updated, args.gold)

    print(f"updated {args.gold}")


def _print_merge_statistics(
    questions: Sequence[GoldQuestion],
    new_labels: Mapping[str, set[str]],
    pending: Sequence[str],
) -> None:
    """Print statistics of the merge operation.

    Prints the number of relevant IDs to add for each question pair, the total
    number of IDs to be merged, and the number of pairs still to be judged.
    """

    by_pair: dict[str, set[str]] = defaultdict(set)
    for q in questions:
        by_pair[q.pair].update(q.relevant)

    total = 0
    for key, values in new_labels.items():
        added = set(values) - by_pair[key]
        total += len(added)
        print(f"{key} +{len(added)} {' '.join(sorted(added))}".rstrip())

    print(f"total {total} relevant ids to be added")
    print(f"pending: {len(pending)} pairs")


# --- gold pool command ---------------------------------------------------


def cmd_gold_pool(args: argparse.Namespace) -> None:
    """Pool new candidate chunks for the gold set and report the pool sizes.

    With --write, append the new candidates to the judgements file, unjudged.
    """
    chunks = load_or_build_chunks()
    texts = {chunk.id: chunk.text for chunk in chunks}
    questions = load_gold(args.gold)
    retrievers = {
        name: make_retriever(name, DEFAULT_MODEL, chunks) for name in args.retrievers
    }

    pools = build_pools(
        questions, retrievers, k=args.k, pooled=load_pooled(args.judgements)
    )

    _print_pool_statistics(pools, texts)

    if not args.write:
        return

    judgements = build_pool_records(pools, questions, texts)

    append_judgements(args.judgements, judgements)

    print(f"wrote {len(judgements)} lines to {args.judgements}")


def _print_pool_statistics(
    pools: Mapping[str, list[str]], texts: Mapping[str, str]
) -> None:
    """Print the number of candidates per pair, then the total chunks and words."""
    for pair, chunk_ids in pools.items():
        print(f"{pair}  {len(chunk_ids):>3}")

    total = sum(len(chunk_ids) for chunk_ids in pools.values())
    words = sum(len(texts[c].split()) for ids in pools.values() for c in ids)
    print(f"total  {total} chunks, {words} words")


# --- build command -------------------------------------------------------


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


# --- query command -------------------------------------------------------


def cmd_query(args: argparse.Namespace) -> None:
    """The `query` command: search the chunks and print the top results."""
    chunks = load_or_build_chunks()
    retriever = make_retriever(args.retriever, args.model, chunks)
    results = retriever.search(args.text, k=args.k)
    print_results(results, chunks)


# --- evaluate command -------------------------------------------------------


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Run each retriever on the gold questions and print the results tables.

    One table per metric, preceded by the gold file's sha256 so every table
    records which version of the gold set produced it. With --markdown, the same
    tables are also written to a file.
    """

    from actqa.evaluation.report import (
        METRIC_NAMES,
        Metric,
        format_table,
        long_chunk_pairs,
        score_questions,
        summary_table,
    )

    chunks = load_or_build_chunks()
    questions = load_gold(args.gold)
    gold_hash = hashlib.sha256(args.gold.read_bytes()).hexdigest()

    check_labels(questions, [chunk.id for chunk in chunks])

    retrievers = {
        name: make_retriever(name, DEFAULT_MODEL, chunks) for name in args.retrievers
    }

    rankings: dict[str, dict[str, list[str]]] = {}

    for name, retriever in retrievers.items():
        label = _retriever_label(name, DEFAULT_MODEL)
        rankings[label] = {}
        for q in questions:
            results = retriever.search(q.question, k=args.k)
            rankings[label][q.id] = [chunk_id for chunk_id, _ in results]

    baseline = (
        _retriever_label(args.baseline, DEFAULT_MODEL)
        if args.baseline is not None
        else None
    )

    scores = score_questions(questions, rankings, args.k)

    parts = [f"Gold file sha256: `{gold_hash}`"]
    print(f"Gold file version: {gold_hash}")
    for metric in Metric:
        table = format_table(summary_table(scores, metric, baseline))

        print(f"{METRIC_NAMES[metric]}@{args.k}")
        print(table.to_string(index=False))
        print()

        parts.append(f"## {METRIC_NAMES[metric]}@{args.k}")
        parts.append(table.to_markdown(index=False))

    if args.long_chunks:
        counts, limit = _token_counts(chunks, args.long_chunk_model)
        long_pairs = long_chunk_pairs(questions, counts, limit)
        if not long_pairs:
            message = (
                f"No pair has all its relevant chunks over {limit} tokens; "
                "no long-chunk tables."
            )
            print(message)
            parts.append(message)
        else:
            mask = scores["pair"].isin(long_pairs)
            long_scores = scores.loc[mask]
            other_scores = scores.loc[~mask]

            for metric in Metric:
                table = format_table(summary_table(long_scores, metric, baseline))

                print(f"{METRIC_NAMES[metric]}@{args.k} on long-chunk pairs")
                print(table.to_string(index=False))
                print()

                parts.append(f"## {METRIC_NAMES[metric]}@{args.k} on long-chunk pairs")
                parts.append(table.to_markdown(index=False))

            if other_scores.empty:
                message = "Every pair is a long-chunk pair; no other-pairs tables."
                print(message)
                parts.append(message)
            else:
                for metric in Metric:
                    table = format_table(summary_table(other_scores, metric, baseline))

                    print(f"{METRIC_NAMES[metric]}@{args.k} on other pairs")
                    print(table.to_string(index=False))
                    print()

                    parts.append(f"## {METRIC_NAMES[metric]}@{args.k} on other pairs")
                    parts.append(table.to_markdown(index=False))

    if args.k > POOL_DEPTH:
        note = (
            f"Note: ranks beyond {POOL_DEPTH} include unjudged chunks,"
            " counted as not relevant, so scores are lower bounds."
        )
        print(note)
        parts.append(note)

    if args.markdown is not None:
        args.markdown.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def _retriever_label(name: str, model: str) -> str:
    """Name a retriever in the results tables: bm25, or the dense model used."""
    return name if name == "bm25" else f"dense ({model})"


def _token_counts(chunks: list[Chunk], model_name: str) -> tuple[dict[str, int], int]:
    """Count each chunk's tokens with the model's tokenizer, special tokens included.

    Returns the counts by chunk ID and the model's maximum input length, the
    limit beyond which the encoder truncates.
    """

    from transformers import AutoTokenizer, logging

    logging.set_verbosity_error()

    tokenizer = AutoTokenizer.from_pretrained(KNOWN_MODELS[model_name].model_id)

    counts: dict[str, int] = {}
    counts = {chunk.id: len(tokenizer.encode(chunk.text)) for chunk in chunks}

    return counts, tokenizer.model_max_length


# --- commands' helpers -----------------------------------------------------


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
