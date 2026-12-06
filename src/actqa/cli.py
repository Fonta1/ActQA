"""Command-line entry point: build the AI Act chunk dataset."""

from collections import Counter
from pathlib import Path

from actqa.corpus import parse_act
from actqa.dataset import save_chunks
from actqa.source import AI_ACT_CACHE, AI_ACT_SHA256, AI_ACT_URL, load_source

AI_ACT_CHUNKS = Path("data/ai_act_chunks.jsonl")


def main() -> None:
    """Download (or load from cache) the AI Act,
    parse it and write the chunks as JSONL."""
    html = load_source(AI_ACT_URL, AI_ACT_CACHE, AI_ACT_SHA256).decode("utf-8")
    chunks = parse_act(html)
    save_chunks(chunks, AI_ACT_CHUNKS)

    counts = Counter(chunk.kind for chunk in chunks)
    print(f"Wrote {len(chunks)} chunks to {AI_ACT_CHUNKS}")
    for kind in ("recital", "article", "annex"):
        print(f"  {kind:8} {counts[kind]}")
