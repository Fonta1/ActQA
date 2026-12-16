import dataclasses
import json
from pathlib import Path

from actqa.corpus import Chunk


def load_chunks(path: Path) -> list[Chunk]:
    """Load chunks from a file."""
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            stored_id = record.pop("id")
            chunk = Chunk(**record)
            if chunk.id != stored_id:
                raise ValueError(
                    f"Line {line_number}: stored id {stored_id!r} does not"
                    f" match computed id {chunk.id!r}"
                )
            chunks.append(chunk)

    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """Save chunks to a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            chunk_dict = dataclasses.asdict(chunk)
            record = {"id": chunk.id, **chunk_dict}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
