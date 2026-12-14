# F09-T03 validation — true CUDA batched decode and continuous scheduling

Base PR #32 `ad8da67`. PR #33 pending strict Windows audit and merge. No changes to engines, scheduler or original numerical criteria during validation.

## Evidence and environment

- Windows terminal: 15/15 CTest (3.72 s), 111/111 Python (6.293 s), two sets of 100 scheduler stress repetitions (4.02 s and 3.60 s). 90 successes, six controlled failures, 548 matching generated IDs, 22 independent baseline selections, 156672 diagnostic comparisons with max absolute error zero. Original Windows JSON remains in the user's repo; strict auditor checks real BPE, outputs, histogram and three executable hashes there.
- Colab T4 SM75, 15360 MiB, driver 580.82.07, NVCC 13.0.88, GCC 13.3.0, Release FP32. All 19 commands exit 0, 24 CTest, 111 Python, 100 scheduler stress repetitions. Original first failed archive retained: 273 files, missing tiny_window8/config.json; build and regression passed but diagnostic stopped before CUDA. Corrected bundle 274 files with three frozen config hashes.
- Local archived Linux synthetic BPE: 14 CTest, 111 Python, 100 stress repeats, TSAN and UBSan exit 0; 90 successes, six controlled failures, 548 IDs, 22 selections and 156672 diagnostic comparisons, error zero. Synthetic TSV exact LF hash required; temporary normalization only, real BPE byte hash remains strict.

## Correctness

Each of three models (tiny_random, tiny_window8, trained) has 51 diagnostic rows of 1024 logits per backend, covering slots, mixed positions, prefill, decode widths 1/2/4/8/16, context limit and reuse. 306 rows / 313344 comparisons recalculated locally from captured decimal logits. CPU diagnostic actual and reference identical, and GPU references exactly equal CPU references. GPU max absolute error 1.5e-7 for each tiny model, 1.2400000001022704e-5 for trained; all argmax agree and all meet atol .001 + rtol .0001*abs(reference). Seven rejected operations per model/backend (42 total). 180 successes, 12 expected failures, 1096 generated IDs matched isolated reference; 44 baseline sampling decisions independently recalculated (45056 baseline logits). Both backends agree on four baseline IDs, continuation bytes, context and stop reason. Local partial audit cannot independently encode/decode real BPE because original merges absent; strict Windows audit does so for both reports.

Compute Sanitizer: five diagnostic traces (memcheck/racecheck/initcheck/synccheck tiny_window8, memcheck trained) exactly equal normal report, 261120 additional comparisons. Racecheck zero hazards/warnings; all other logs zero errors. Memcheck server (4 clients, 4 slots, continuous) nine successes, one expected failure, 56 matching IDs. GPU binaries not supplied locally; sanitizer reports and traces verified. These are tested scenarios, not proof of universal race freedom.

## Diagnostic scheduling (not formal performance)

16 clients, four slots, 33 successful requests, one controlled failure, 188 generated IDs, 163 post-prefill decode positions in either policy. CUDA static histogram B1/B2/B3/B4 = 36/23/27/0 (86 rounds, average 163/86=1.89535, occupancy 47.38%); continuous = 21/2/6/30 (59 rounds, average 163/59=2.76271, occupancy 69.07%), 30 admissions while other sequences active vs zero static. 31.40% fewer rounds. Windows static 67/12/8/12 (99 rounds), continuous 21/2/6/30 (59 rounds), 40.40% fewer rounds. Arrival interleavings are not identical across runs; static policy waits for current group to drain, so the histogram is a diagnostic and does not establish a causal timing speedup. Prefill remains individual, decode uses batched GPU operations; no network transport or token streaming. Cache 3164160 bytes/slot for trained, 12656640 bytes for four slots (excludes workspace and weights). Formal latency/throughput and mutex-vs-atomic metrics pending F09-T04.

## Reproduction and audit

Run `python -X utf8 scripts/verify_f09_t03_evidence.py` on Windows with original report `docs/evidence/F09_T03_continuous_windows.json` and original build. Local partial mode verified 266/274 bundle members (242 raw, 24 newline-equivalent); eight missing original real tokenizer and seven course files. Source and frozen artifact pins verified, original failed and corrected archives retained. No new GPU run locally. Strict audit must pass before commit. The original Colab report is preserved inside the evidence ZIP; no redundant uncompressed copy required.
