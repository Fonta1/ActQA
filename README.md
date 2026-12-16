# ActQA

[![tests](https://github.com/Fonta1/ActQA/actions/workflows/tests.yml/badge.svg)](https://github.com/Fonta1/ActQA/actions/workflows/tests.yml)

Question answering over the EU AI Act (Regulation (EU) 2024/1689).

It currently provides a clean, tested corpus of the Act, split along its own structure with stable chunk IDs, and two retrievers to search it: BM25 keyword search and dense embedding search.

## The corpus

The Act is split along its own structure, so every chunk can be cited the way the Act cites itself:

| Kind | Chunks | Unit | Example ID |
|---|---|---|---|
| Recitals | 180 | one recital | `rct12` |
| Articles | 586 | one numbered paragraph; one chunk for articles without numbered paragraphs; one per definition in Article 3 | `art7.par2`, `art4`, `art3.pt4` |
| Annexes | 13 | one annex | `anxIII` |

779 chunks in total. Median length: 56 words for article chunks, 156 for recitals, 444 for annexes.

Each line of `ai_act_chunks.jsonl` is one chunk:

```json
{"id": "art1.par1", "kind": "article", "text": "1. The purpose of this Regulation is to improve the functioning of the internal market and promote the uptake of human-centric and trustworthy artificial intelligence (AI), while ensuring a high level of protection of health, safety, fundamental rights enshrined in the Charter, including democracy, the rule of law and environmental protection, against the harmful effects of AI systems in the Union and supporting innovation.", "number": "1", "paragraph": 1, "title": "Subject matter`", "point": null}
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Fonta1/ActQA.git
cd ActQA
uv run actqa build      # downloads, verifies and parses the Act; writes data/ai_act_chunks.jsonl
uv run actqa query "obligations of deployers"
```

Run the commands from the repository root: data is read from and written to `data/` there.

Load the chunks in Python:

```python
from pathlib import Path
from actqa.dataset import load_chunks

chunks = load_chunks(Path("data/ai_act_chunks.jsonl"))
```

The JSONL file is also attached to each [release](https://github.com/Fonta1/ActQA/releases).

## Searching the Act

```bash
uv run actqa query "obligations of deployers"                      # BM25, top 3
uv run actqa query "obligations of deployers" --retriever dense    # embeddings
uv run actqa query "emotion recognition" -k 5                      # top 5
```

If the chunk dataset does not exist yet, `query` builds it first.

```
rank  chunk           score  text
   1  art26.par3       0.81  3. The obligations set out in paragraphs 1 and 2, are without prejudice to ot...
   2  rct91            0.79  (91) Given the nature of AI systems and the risks to safety and fundamental r...
   3  art27.par2       0.77  2. The obligation laid down in paragraph 1 applies to the first use of the hi...
```

| Option | Values | Default |
|---|---|---|
| `--retriever` | `bm25`, `dense` | `bm25` |
| `--model` | `bge-small` ([BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)); dense only | `bge-small` |
| `-k` | number of results | `3` |

- **BM25** (the default) starts instantly and needs no model.
- **Dense** downloads the model on first use (about 130 MB) and runs on a GPU if PyTorch finds one. Chunk embeddings are cached in `data/embeddings/`, so the corpus is encoded only once per model.

## Source and integrity

The Act is downloaded as XHTML from the Publications Office's CELLAR repository (`https://publications.europa.eu/resource/celex/32024R1689`), the endpoint intended for programmatic access. The download is cached locally and must match a pinned SHA-256 hash; any mismatch is an error, so every build uses exactly the same source.

## Design choices

- **IDs follow the document's structure** (article → paragraph → point), so they stay stable when the parser changes and match how the Act is cited.
- **Each chunk reads on its own:** paragraph and point labels stay in the text; definitions carry Article 3's introductory sentence.
- **Validation fails loudly:** checksum mismatches, unexpected definition labels and inconsistent stored IDs raise errors instead of producing silently wrong data.
- **BM25 is implemented from its formula**, with the non-negative IDF used by Lucene, and tested against scores computed by hand.
- **Embedding models are swappable:** the dense retriever depends only on a small `Encoder` interface, so tests run with a fake encoder and no model download.
- **Embeddings are cached by content:** each cache file is named by a hash of the model, its document prompt and the chunk texts, so any change produces a new file instead of reusing stale vectors.
- **Heavy dependencies load only when needed:** BM25 queries never import PyTorch.

## Development

```bash
uv run pre-commit install      # once: run Ruff before every commit
uv run pytest                  # fast tests
uv run pytest -m slow          # integration tests with a real model (downloads it)
uv run ruff check
uv run ruff format --check
```

On Windows, PyTorch is installed with CUDA support from PyTorch's package index; on Linux (including CI), the CPU build is used.

## Licence

Code: [MIT](LICENSE).

The chunk dataset is derived from Regulation (EU) 2024/1689, © European Union, retrieved from the Publications Office (https://publications.europa.eu), and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the text was split into recitals, article paragraphs, definitions and annexes, and whitespace was normalised.