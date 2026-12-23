"""Pool candidate chunks for judging the gold set.

Prints the pool size per pair. With --write, appends the new candidates to the
judgements file, one JSON line per (pair, chunk) with "relevant": null to be
replaced by true or false.

Usage:
    uv run python scripts/make_pool.py            # sizes only
    uv run python scripts/make_pool.py --write    # sizes, then write
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from actqa.cli import DEFAULT_MODEL, load_or_build_chunks, make_retriever
from actqa.evaluation.gold import GoldQuestion, Wording, load_gold
from actqa.evaluation.judgements import build_pools

GOLD_FILE = Path("evaluation/gold.jsonl")
JUDGEMENTS_FILE = Path("evaluation/judgements.jsonl")


def load_pooled(path: Path) -> dict[str, set[str]]:
    """Return the chunks already in the judgements file, by pair."""
    pooled: defaultdict[str, set[str]] = defaultdict(set)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    pooled[record["pair"]].add(record["chunk"])
    return pooled


def main() -> None:
    """Build the pools, report their sizes and optionally write them."""
    parser = argparse.ArgumentParser(
        description="Pool candidate chunks for judging the gold set."
    )
    parser.add_argument("-k", type=int, default=5, help="results per retriever")
    parser.add_argument(
        "--retrievers",
        nargs="+",
        choices=["bm25", "dense"],
        default=["bm25", "dense"],
        help="retrievers to pool from",
    )
    parser.add_argument("--write", action="store_true", help="append to the file")
    args = parser.parse_args()

    chunks = load_or_build_chunks()
    texts = {chunk.id: chunk.text for chunk in chunks}
    questions = load_gold(GOLD_FILE)
    retrievers = {
        name: make_retriever(name, DEFAULT_MODEL, chunks) for name in args.retrievers
    }

    pools = build_pools(
        questions, retrievers, k=args.k, pooled=load_pooled(JUDGEMENTS_FILE)
    )

    for pair, chunk_ids in pools.items():
        print(f"{pair}  {len(chunk_ids):>3}")
    total = sum(len(chunk_ids) for chunk_ids in pools.values())
    words = sum(len(texts[c].split()) for ids in pools.values() for c in ids)
    print(f"total  {total} chunks, {words} words")

    if not args.write:
        return

    by_pair: defaultdict[str, list[GoldQuestion]] = defaultdict(list)
    for question in questions:
        by_pair[question.pair].append(question)

    with JUDGEMENTS_FILE.open("a", encoding="utf-8") as f:
        for pair, chunk_ids in pools.items():
            by_wording = {q.wording: q for q in by_pair[pair]}
            lexical = by_wording[Wording.LEXICAL]
            paraphrase = by_wording[Wording.PARAPHRASE]

            for chunk_id in chunk_ids:
                record = {
                    "pair": pair,
                    "questions": [lexical.question, paraphrase.question],
                    "labelled": list(lexical.relevant),
                    "chunk": chunk_id,
                    "text": texts[chunk_id],
                    "relevant": None,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {total} lines to {JUDGEMENTS_FILE}")


if __name__ == "__main__":
    main()
