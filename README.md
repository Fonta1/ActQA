# ActQA

[![tests](https://github.com/Fonta1/ActQA/actions/workflows/tests.yml/badge.svg)](https://github.com/Fonta1/ActQA/actions/workflows/tests.yml)

Question answering over the EU AI Act (Regulation (EU) 2024/1689).

This first release provides the foundation: a clean, tested corpus of the Act, split along its own structure, with stable chunk IDs that can be cited the way the Act cites itself.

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
uv run actqa        # downloads, verifies and parses the Act; writes data/ai_act_chunks.jsonl
```

Load the chunks in Python:

```python
from pathlib import Path
from actqa.dataset import load_chunks

chunks = load_chunks(Path("data/ai_act_chunks.jsonl"))
```

The JSONL file is also attached to each [release](https://github.com/Fonta1/ActQA/releases).

## Source and integrity

The Act is downloaded as XHTML from the Publications Office's CELLAR repository (`https://publications.europa.eu/resource/celex/32024R1689`), the endpoint intended for programmatic access. The download is cached locally and must match a pinned SHA-256 hash; any mismatch is an error, so every build uses exactly the same source.

## Design choices

- **IDs follow the document's structure** (article → paragraph → point), so they stay stable when the parser changes and match how the Act is cited.
- **Each chunk reads on its own:** paragraph and point labels stay in the text; definitions carry Article 3's introductory sentence.
- **Validation fails loudly:** checksum mismatches, unexpected definition labels and inconsistent stored IDs raise errors instead of producing silently wrong data.

## Development

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```

## Licence

Code: [MIT](LICENSE).

The chunk dataset is derived from Regulation (EU) 2024/1689, © European Union, retrieved from the Publications Office (https://publications.europa.eu), and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the text was split into recitals, article paragraphs, definitions and annexes, and whitespace was normalised.