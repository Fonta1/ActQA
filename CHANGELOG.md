# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-16

### Added
- BM25 retrieval (`actqa.bm25`), implemented from the formula with Lucene's
  non-negative IDF.
- Dense retrieval (`actqa.dense`): cosine search over normalised embeddings,
  with the embedding model behind an `Encoder` interface, a sentence-transformers
  encoder, and a registry of known models (`bge-small`).
- Embedding cache: document embeddings are stored in `data/embeddings/`, named
  by a hash of the encoder's fingerprint and the chunk texts.
- `actqa query` command, with `--retriever`, `--model` and `-k`. It builds the
  chunk dataset first if it is missing.
- Pre-commit hook for Ruff.

### Changed
- **Breaking:** the CLI now has subcommands. Building the dataset is
  `actqa build` (previously plain `actqa`).

### Fixed
- The error for a stored chunk ID that does not match its computed ID now shows
  the computed ID.

## [0.1.0] - 2026-12-06

### Added
- AI Act corpus: download from CELLAR with a pinned SHA-256 checksum, and
  parsing into 779 chunks (recitals, article paragraphs, Article 3 definitions,
  annexes) with stable IDs.
- JSONL export and loader for the chunk dataset.
- `actqa` command to build the dataset.

[Unreleased]: https://github.com/Fonta1/ActQA/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Fonta1/ActQA/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Fonta1/ActQA/releases/tag/v0.1.0