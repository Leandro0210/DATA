# F01-T02 — Corpus cleaning

Base: main `2eac082`, PR #2 merged; commit `f4be3f1`. The user reported 4/4 raw file hashes verified, 85 accepted documents, 3,005,159 text bytes. No real clean corpus has been examined yet.

## Contract and scope

- Input: `data/raw/football` (immutable). Recompute all four exported file hashes and match every accepted record against the raw manifest (page/revision, text hash, byte length, count). Original per-page HTML is not re-parsed or re-verified in this task.
- Default output: `data/processed/football_clean` (ignored by Git). `articles.jsonl` preserves revision and attribution metadata, raw text hash and clean hash. `corpus_clean.txt` is a preview, not an input for BPE training; F01-T03 performs document-level splits.
- `decisions.jsonl` records every accepted raw document, decision and reason, original and normalized text byte counts; `review.jsonl` includes previews/categories for ambiguous cases. Excluded items are never deleted from raw snapshots. `ATTRIBUTION.txt` identifies source revisions and transformations; original licensing exceptions still apply.
- Target: at least 2,000,000 UTF-8 bytes of document text (excludes separators). Below target returns exit 2, with diagnostic outputs retained; fatal errors exit 1.

## Cleaning and relevance

NFC, selected invisible formatting artifacts, horizontal whitespace, punctuation spacing and residual numeric citations. Paragraphs are retained; numbers, accents, capitalization are kept. The upstream extractor already skips HTML tables, lists, navigation and citation elements. No claim that all noise is removed. Numeric bracket references can be ambiguous and the raw text is preserved for audit.

Scope decision: association football, including men's and women's football; excludes other codes, futsal and beach football for V1. Title patterns identify explicit other sports; lead/category signals identify probable football articles; ambiguous records are quarantined. Historical mentions of other codes alone are not grounds for exclusion. `configs/football_cleaning.json` supports exact title decisions with reasons. This is a heuristic, not a validated semantic classifier. Review all uncertain cases and sample retained articles before F01-T03. Do not accept documents solely to hit size target.

## Deduplication

Exact SHA-256 of normalized text. Approximate: sets of case-folded five-word shingles, Jaccard intersection/union >= 0.85, preserving first accepted document in acquisition order. Length-ratio bound skips impossible comparisons without changing results. Compare only accepted representatives; not a transitive clustering or containment detector. Shared paragraphs and short excerpts may remain; review in F01-T03. Complexity worst-case quadratic in number of documents; acceptable initial small corpus, not proven at 50 MB. Threshold is a proposed starting point, not empirically tuned.

## Parallelism and experiment

Independent normalization/classification runs sequentially (`--workers 1`) or via process pool (`--workers 4`, spawn for cross-platform portability); map preserves input order. Deduplication remains sequential because first-wins ordering is a dependency. Course connection: data parallelism and fan-out/fan-in, not a replacement for C++ multithreading or CUDA requirements. Processes avoid Python GIL for Python text processing at cost of startup/IPC. `timings` reports preparation (including pool creation) and dedup stages separately, excluding file reads and writes. Compare `files` hashes between two output directories; manifest hashes differ due to timings/workers. Single runs are diagnostics, not a formal benchmark. A later controlled sweep uses warm-up and repeated runs with median/spread.

## Validation

13 synthetic offline tests in Linux, including spawn-mode CLI 1/2-worker file-hash equality and raw preservation. No real Wikipedia records supplied to the cleaning implementation in this environment. Windows and corpus-specific correctness/quality/size are pending. If target is missed, inspect exclusions; if necessary extend acquisition with same raw config to 4 MB, preserving original snapshots. Never lower quality solely to meet target.
