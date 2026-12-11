# F02-T05 — Frozen-model encoding and binary export
Base `0d1516c` (PR #8 integrated). No changes to the four BPE training backends.

## Usage
Build Release with `data_bpe_codec`, then `python -X utf8 scripts/export_bpe_dataset.py`. Default output: `data/processed/football_small_v1_tokens/`. Use `--verify-only` to audit existing files or `--out` with a new directory for reproducibility. The wrapper refuses existing output and overlapping frozen source paths. It checks the frozen manifest, eleven source hashes, source document ranges and hashes, unique page/revision IDs, training provenance, and exact 768-merge model SHA-256. No model learning occurs.

`data_bpe_codec encode MODEL INPUT OUTPUT` and `data_bpe_codec decode MODEL INPUT OUTPUT` accept binary files, including empty prompts and arbitrary bytes. `data_bpe_codec corpus MODEL TEXT OFFSETS OUTPUT` encodes independent documents with the existing C++ merge operation. The Python wrapper independently decodes actual serialized LE token bytes, checks token range, document boundaries and reconstructs every document exactly. This verifies reversibility; a second export independently checks deterministic encoding. The train token count must be 872312 for the frozen data.

## Output contract
`train.bin`, `val.bin`, `test.bin`: flat unsigned 16-bit little-endian token IDs, no header, no special tokens. Each `.offsets.tsv` contains page_id, revision_id, start_token, length_tokens, source_sha256, token_sha256. Token offsets count elements, not bytes. Source LF LF separators are excluded (not document contents); the exact original split text can be reconstructed by joining decoded documents with LF LF. No merges across articles or splits. Copy `merges.tsv` and `ATTRIBUTION.txt`; deterministic `manifest.json` records all eight artifact hashes and metrics. Separate `report.json` records diagnostic timing and codec executable hash, not part of the deterministic manifest. `--verify-only` checks output hashes and independent round-trip, not timing reproducibility or replay of merge ranks.

## Training window policy
The teacher's flat binary format is preserved. The reference trainer's flat random sampling can cross documents; F03 must use the offsets to sample context+next-token target within a single article (for context 256, valid starts per document = max(0, length-256)). This sampler is not implemented in F02-T05. Do not insert EOS, padding or arbitrary separators into the frozen 1024-token vocabulary. The held-out test split is for final evaluation, not model selection.

## Validation scope
Linux Release diagnostic CTest 4/4, reference header absent; 8 new Python integration tests and 33 prior Python tests. Real corpus export and Windows validation pending. Single-pass encode throughput excludes I/O and model loading; it is not a formal 10-run benchmark. Historical CMake source hashes in earlier validation scripts refer to their original PR commits; new CMake integration changes the file intentionally.
