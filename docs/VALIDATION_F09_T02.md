# F09-T02 — Real inference server validation

Base PR #31 merge `a05bf9d`; feature `feature/real-inference-server`. The initial 257-member bundle failed before compilation because the previous validation pin was not packaged. The patch included `docs/evidence/F08_T03_validation.json`, added early failure diagnostics, and retained all source and artifact controls. Both original Colab archives are preserved.

## Results

| Test | Windows CPU | Colab T4 |
|---|---:|---:|
| CTest | 14/14 (8.18 s) | 23/23 (4.84 s) |
| Python | 107/107 (6.286 s) | 107/107 (1.208 s) |
| Backends | 2 | 4 |
| Probes (1, 4, 16 clients per backend) | 6 | 12 |
| Successful requests | 90 | 180 |
| Controlled failures | 6 | 12 |
| Generated IDs matched isolated CLI | 380 | 760 |
| Independently regenerated isolated IDs | 32 | 64 |

Colab: Tesla T4 SM75, 15360 MiB, driver 580.82.07, NVCC 13.0.88, Release FP32, 14/14 successful commands. Every probe reached the configured peak of 1, 4 or 16 outstanding requests. All four backends matched IDs, bytes and context for all four isolated cases. Independent local sampling replay used all 65536 isolated logits; each server response matched the corresponding isolated baseline, including unique IDs, schedule, bytes, position, stop and drained metrics. Frozen greedy prefix (6 IDs per backend) matched F03. Unicode continuation can start with a partial UTF-8 byte; preserve bytes, not a claim of valid UTF-8 for all generated continuations.

Two additional four-client Memcheck runs (naive and optimized) had zero reported errors, each with nine successful responses, one controlled failure, and 38 generated IDs matching its baseline. These runs are separate from the main 180 successes and 760 IDs. Memcheck timings are not performance results.

Local audit: 250/258 bundle members (228 raw, 22 newline-equivalent), 11 source and 10 frozen artifact hashes, all 64 isolated decisions and 760 server response IDs rechecked; both Memcheck outputs checked against baselines. The local synthetic-BPE report also re-audited (90 successes, 380 IDs, 32 isolated IDs). The real merges and seven original course files are unavailable locally; Windows packaging passed all 258 members. Real BPE encode/decode is rechecked by the strict auditor on the user's checkout. Original Windows JSON and executable bytes were not supplied; strict audit requires the existing Windows JSON and both original executables, and compares Windows CPU outputs with Colab CPU outputs. Windows terminal evidence is archived. No changes to engines or scheduler in validation.

This is concurrent admission with serial FIFO request execution, not continuous batching, simultaneous GPU kernels for different requests, network service or a formal throughput benchmark. Next: F09-T03 actual batched decode and continuous scheduling. Merge PR #32 only after `python -X utf8 scripts/verify_f09_t02_evidence.py` passes in Windows.

## Windows synthetic-tokenizer audit correction

The strict audit on Windows reached the synthetic Linux report and failed with `ValueError: report identity`. Reproduced locally by converting the archived synthetic TSV from LF to CRLF. The Linux report pins SHA-256 `e6ad87ffd31669e4ceac81994121452b6e2a612f7419551438031fb2aea31d64`; the CRLF variant hashes to `d98c643ab2a02d28275fe972afeccdb60cc5200fb8423835bff8a59bac585f8a`. The corrected final auditor accepts a temporary LF copy only if its exact SHA-256 matches the pinned Linux report. It leaves the original file and all archived reports unchanged and does not relax the real BPE hash, source pins or executable checks. Local tests: original CRLF failure reproduced; corrected CRLF audit verified 90 successful requests, 380 matching IDs and 32 independent selections; altered TSV content rejected; full local partial audit passed. Strict Windows audit remains required. No GPU or Windows rebuild required.
