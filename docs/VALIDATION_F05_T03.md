# F05-T03 — Validation and CPU scaling results

Base merge: `784b87d` (PR #18). Windows terminal reported successful Release build, CTest 11/11 (8.44 s), Python 47/47 (6.579 s), smoke 24 measured + 12 warmup / 184320 logits bit-exact and formal 300 measured + 60 warmup / 12165120 logits bit-exact. Original formal `--verify-report` returned PASS. Linux archived smoke re-audited; 37 benchmark source hashes, frozen artifacts and five BPE TSAN source hashes independently checked against reconstructed project. Linux strict compilation and synthetic BPE TSAN exit 0 in archived evidence. No new sanitizer execution in this validation turn.

## Formal Windows results (printed medians, not raw runs)

| N | Best prefill workers | Seq ms | Best ms | Speedup | Best decode workers | Seq ms/token | Best ms/token | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 39.7381 | 15.8762 | 2.503 | 4 | 5.3844 | 3.0815 | 1.747 |
| 32 | 8 | 123.2896 | 32.4941 | 3.794 | 4 | 4.6772 | 3.1135 | 1.502 |
| 64 | 8 | 244.6945 | 47.8736 | 5.111 | 4 | 4.4663 | 3.0671 | 1.456 |
| 128 | 16 | 497.6767 | 84.5747 | 5.884 | 4 | 4.6114 | 3.1376 | 1.470 |
| 192 | 16 | 748.7736 | 114.5135 | 6.539 | 4 | 4.6528 | 3.2810 | 1.418 |

At N=192, prefill reduction is 84.71%, efficiency vs seq 40.87%; MT-1 / MT-16 is approximately 6.837x (42.73% efficiency). At N=8, MT-4 decode reduces latency by 42.77% and yields approximately 324.5 tokens/s vs 185.7 for seq (inverse of printed median latency). N=64 MT-4 has lowest absolute decode latency (3.0671 ms/token, approximately 326.0 tokens/s). MT-16 decode is 1.38–1.64x slower than seq across tested lengths. Tiny smoke has no MT advantage against seq in the printed medians. These observations are consistent with limited decode parallelism and scheduling overhead; no profiling isolates causes. Best settings are empirical, not universal or an implemented dynamic policy. No inferential significance claim.

## Provenance and local gate

`F05_T03_validation.json` freezes the 42 rounded printed rows, terminal digest, known source/artifact pins and reported test counts. The formal table printed twice matched exactly. Windows raw reports and executable were not supplied to the assistant: their hashes, individual times, percentiles and total-latency medians cannot be independently assessed here. Do not reconstruct missing rows or add medians of separate phases and claim a measured total median. Both original Windows reports must remain unchanged and be checked using `python -X utf8 scripts/verify_f05_t03_evidence.py` before rebuilding or committing. The script calls the existing report verifier for each, checks printed medians/speedups and counts against the terminal capture, validates the original executable hash, and audits archived Linux evidence. `--linux-only` was run successfully here and intentionally does not claim Windows raw/executable verification. The artifact/source pins are snapshot-specific; later source changes invalidate this historical verifier until the original snapshot is checked out. No GPU speedup or same-host CPU/GPU comparison yet.
